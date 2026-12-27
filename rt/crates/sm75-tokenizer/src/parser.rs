use crate::chat::ToolDefinition;
use crate::special::{
    TOK_MUSE_ATEM_EOT, TOK_MUSE_EOM, TOK_MUSE_EOT, TOK_MUSE_MESSAGE, TOK_MUSE_START,
    TOK_THINK_END, TOK_THINK_START, TOK_TOOL_CALL_END, TOK_TOOL_CALL_START,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};

const MUSE_ASSISTANT_START: &str = "<|start|>assistant";
const MUSE_END_TAGS: [&str; 3] = [TOK_MUSE_EOM, TOK_MUSE_EOT, TOK_MUSE_ATEM_EOT];
const ATEM_CALLS_START: &str = "<atem:function_calls>";
const ATEM_CALLS_END: &str = "</atem:function_calls>";
const ATEM_INVOKE_OPEN: &str = "<atem:invoke";
const ATEM_INVOKE_END: &str = "</atem:invoke>";
const ATEM_PARAM_OPEN: &str = "<atem:parameter";
const ATEM_PARAM_END: &str = "</atem:parameter>";

/// Env var controlling whether undeclared tool calls are forwarded (default `true`,
/// matching `FT_TOOLCALL_FORWARD_UNKNOWN_TOOLS=1`).
pub const ENV_TOOLCALL_FORWARD_UNKNOWN: &str = "SM75_TOOLCALL_FORWARD_UNKNOWN";

/// Env var controlling legacy `<tool_call>` JSON/XML compatibility fallback (default `true`).
pub const ENV_TOOLCALL_COMPAT_MODE: &str = "SM75_TOOLCALL_COMPAT_MODE";

/// Parse a boolean tool-call compat env value (`0|false|off|no` -> `false`,
/// `1|true|on|yes` -> `true`), returning `default_val` when unset or unrecognized.
pub fn parse_toolcall_env_bool(raw: Option<&str>, default_val: bool) -> bool {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "false" | "off" | "no") => false,
        Some("1" | "true" | "on" | "yes") => true,
        _ => default_val,
    }
}

fn env_toolcall_forward_unknown() -> bool {
    parse_toolcall_env_bool(
        std::env::var(ENV_TOOLCALL_FORWARD_UNKNOWN).ok().as_deref(),
        true,
    )
}

fn env_toolcall_compat_mode() -> bool {
    parse_toolcall_env_bool(
        std::env::var(ENV_TOOLCALL_COMPAT_MODE).ok().as_deref(),
        true,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParserKind {
    /// Qwen4 native XML tool-call parser
    /// (`<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`)
    /// with JSON fallback and `<think>...</think>` reasoning separation.
    Qwen4,
    /// Qwen3-Coder XML tool-call parser
    /// (`<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`)
    /// with JSON Schema type coercion and JSON fallback.
    Qwen3Coder,
    /// Muse-Glimmer ATEM recipient-framed parser
    /// (`<|start|>assistant to=<recipient><|message|>...<|eom|>/<|eot|>/<|end_of_text|>`).
    MuseGlimmer,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallDelta {
    pub index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub arguments: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedDelta {
    pub content: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCallDelta>,
}

impl ParsedDelta {
    pub fn is_empty(&self) -> bool {
        self.content.as_deref().map_or(true, str::is_empty)
            && self
                .reasoning_content
                .as_deref()
                .map_or(true, str::is_empty)
            && self.tool_calls.is_empty()
    }

    fn push_content(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        self.content.get_or_insert_with(String::new).push_str(text);
    }

    fn push_reasoning(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        self.reasoning_content
            .get_or_insert_with(String::new)
            .push_str(text);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Normal,
    Thinking,
    InToolCall,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum MuseState {
    Header,
    Content,
    Reasoning,
    ToolBody { recipient: String },
}

/// Zero-regex streaming state-machine parser for `<think>...</think>`,
/// `<tool_call>...</tool_call>` (Qwen4 JSON / Qwen3-Coder XML), and Muse-Glimmer
/// ATEM recipient-framed streams (`to=self`, `to=commentary`, `to=<func>`, `to=user`).
///
/// Handles arbitrary UTF-8 boundaries and multi-chunk split tags (e.g. `<thi` + `nk>`,
/// `<tool_` + `call>`, `<|start|>assis` + `tant to=self<|mess` + `age|>`) with O(n)
/// single-pass scanning and zero regex dependencies.
#[derive(Debug, Clone)]
pub struct StreamOutputParser {
    kind: ParserKind,
    tools: Vec<ToolDefinition>,
    tool_parsing_enabled: bool,
    forward_unknown_tools: bool,
    toolcall_compat_mode: bool,
    state: ParserState,
    muse_state: MuseState,
    allow_leading_think_end_strip: bool,
    trim_leading_after_think: bool,
    pending: String,
    tool_buf: String,
    next_tool_index: usize,
    call_id_prefix: String,
    emitted_tool_calls: bool,
}

impl StreamOutputParser {
    pub fn new(kind: ParserKind, tools: Vec<ToolDefinition>) -> Self {
        Self {
            kind,
            tools,
            tool_parsing_enabled: true,
            forward_unknown_tools: env_toolcall_forward_unknown(),
            toolcall_compat_mode: env_toolcall_compat_mode(),
            state: ParserState::Normal,
            muse_state: MuseState::Header,
            allow_leading_think_end_strip: true,
            trim_leading_after_think: false,
            pending: String::new(),
            tool_buf: String::new(),
            next_tool_index: 0,
            call_id_prefix: "call_sm75".to_string(),
            emitted_tool_calls: false,
        }
    }

    /// Enable or disable `<tool_call>...</tool_call>` interception.
    /// When disabled, `<tool_call>` tags in normal output are emitted verbatim as content.
    pub fn with_tool_parsing(mut self, enabled: bool) -> Self {
        self.tool_parsing_enabled = enabled;
        self
    }

    /// Control whether tool calls whose name is absent from declared `tools` are forwarded
    /// (`SM75_TOOLCALL_FORWARD_UNKNOWN`, default `true`) or strictly filtered to declared schemas.
    pub fn with_forward_unknown_tools(mut self, enabled: bool) -> Self {
        self.forward_unknown_tools = enabled;
        self
    }

    /// Control legacy `<tool_call>` JSON/XML fallback and `"parameters"` alias compatibility
    /// (`SM75_TOOLCALL_COMPAT_MODE`, default `true`).
    pub fn with_toolcall_compat_mode(mut self, enabled: bool) -> Self {
        self.toolcall_compat_mode = enabled;
        self
    }

    pub fn forward_unknown_tools(&self) -> bool {
        self.forward_unknown_tools
    }

    pub fn toolcall_compat_mode(&self) -> bool {
        self.toolcall_compat_mode
    }

    /// Start parser already inside `<think>` (when prompt prefilled `<think>\n`).
    pub fn with_initial_thinking(mut self, in_thinking: bool) -> Self {
        if in_thinking {
            self.state = ParserState::Thinking;
            self.muse_state = MuseState::Reasoning;
            self.allow_leading_think_end_strip = false;
        } else {
            self.state = ParserState::Normal;
            self.muse_state = MuseState::Header;
            self.allow_leading_think_end_strip = true;
        }
        self
    }

    /// Start Muse-Glimmer parser directly in plain-text content mode
    /// (when prompt already ends with `<|start|>assistant to=user<|message|>`).
    pub fn with_initial_muse_content(mut self, enabled: bool) -> Self {
        if enabled {
            self.muse_state = MuseState::Content;
        } else {
            self.muse_state = MuseState::Header;
        }
        self
    }

    /// Override the tool-call ID prefix (e.g. request UUID short prefix).
    pub fn with_call_id_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.call_id_prefix = prefix.into();
        self
    }

    pub fn kind(&self) -> ParserKind {
        self.kind
    }

    pub fn has_tool_calls(&self) -> bool {
        self.emitted_tool_calls
    }

    /// Feed an incremental UTF-8 text chunk and receive immediately safe deltas.
    pub fn feed(&mut self, chunk: &str) -> ParsedDelta {
        let mut out = ParsedDelta::default();
        if chunk.is_empty() {
            return out;
        }
        self.pending.push_str(chunk);
        self.drain(&mut out);
        out
    }

    /// Flush all buffered state at end-of-stream.
    pub fn finish(&mut self) -> ParsedDelta {
        let mut out = ParsedDelta::default();
        self.drain(&mut out);

        let leftover = std::mem::take(&mut self.pending);
        if self.kind == ParserKind::MuseGlimmer {
            let mstate = std::mem::replace(&mut self.muse_state, MuseState::Header);
            match mstate {
                MuseState::Header => {
                    let trimmed = leftover.trim();
                    let is_truncated_to_header = !trimmed.contains(['\r', '\n'])
                        && ("to=".starts_with(trimmed) || trimmed.starts_with("to="));
                    if !trimmed.is_empty()
                        && trimmed != MUSE_ASSISTANT_START
                        && !MUSE_END_TAGS.contains(&trimmed)
                        && !trimmed.starts_with(TOK_MUSE_START)
                        && !is_truncated_to_header
                    {
                        out.push_content(&leftover);
                    }
                }
                MuseState::Content => out.push_content(&leftover),
                MuseState::Reasoning => out.push_reasoning(&leftover),
                MuseState::ToolBody { recipient } => {
                    self.tool_buf.push_str(&leftover);
                    let body = std::mem::take(&mut self.tool_buf);
                    if !body.is_empty() {
                        self.flush_muse_tool_body(&recipient, &body, &mut out);
                    }
                }
            }
            return out;
        }
        match self.state {
            ParserState::Normal => out.push_content(&leftover),
            ParserState::Thinking => out.push_reasoning(&leftover),
            ParserState::InToolCall => {
                self.tool_buf.push_str(&leftover);
                let body = std::mem::take(&mut self.tool_buf);
                if !body.trim().is_empty() {
                    if let Some(tc) = self.parse_tool_call_body(&body) {
                        self.emitted_tool_calls = true;
                        out.tool_calls.push(tc);
                    } else {
                        out.push_content(TOK_TOOL_CALL_START);
                        out.push_content(&body);
                    }
                }
            }
        }
        self.state = ParserState::Normal;
        self.allow_leading_think_end_strip = false;
        self.trim_leading_after_think = false;
        out
    }

    fn drain(&mut self, out: &mut ParsedDelta) {
        if self.kind == ParserKind::MuseGlimmer {
            self.drain_muse(out);
            return;
        }
        loop {
            if self.pending.is_empty() {
                break;
            }
            match self.state {
                ParserState::Normal => {
                    if self.trim_leading_after_think {
                        let trimmed = self.pending.trim_start_matches(|c| c == '\r' || c == '\n');
                        if trimmed.is_empty() {
                            self.pending.clear();
                            break;
                        }
                        let drop_len = self.pending.len() - trimmed.len();
                        if drop_len > 0 {
                            self.pending.drain(..drop_len);
                        }
                        self.trim_leading_after_think = false;
                    }
                    if self.allow_leading_think_end_strip {
                        let ws_len = self
                            .pending
                            .bytes()
                            .take_while(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
                            .count();
                        if ws_len == self.pending.len() {
                            break;
                        }
                        let rest = &self.pending[ws_len..];
                        if rest.starts_with(TOK_THINK_END) {
                            self.pending.drain(..ws_len + TOK_THINK_END.len());
                            self.allow_leading_think_end_strip = false;
                            self.trim_leading_after_think = true;
                            continue;
                        }
                        if is_strict_proper_prefix(rest.as_bytes(), TOK_THINK_END.as_bytes()) {
                            break;
                        }
                        self.allow_leading_think_end_strip = false;
                    }
                    let tags: &[&str] = if self.tool_parsing_enabled {
                        &[TOK_THINK_START, TOK_TOOL_CALL_START]
                    } else {
                        &[TOK_THINK_START]
                    };
                    if let Some((pos, tag)) = find_earliest_tag(&self.pending, tags) {
                        if pos > 0 {
                            out.push_content(&self.pending[..pos]);
                        }
                        self.pending.drain(..pos + tag.len());
                        self.allow_leading_think_end_strip = false;
                        self.state = if tag == TOK_THINK_START {
                            ParserState::Thinking
                        } else {
                            self.tool_buf.clear();
                            ParserState::InToolCall
                        };
                        continue;
                    }
                    let hold_from = find_strict_proper_prefix_suffix(&self.pending, tags);
                    if hold_from > 0 {
                        out.push_content(&self.pending[..hold_from]);
                        self.pending.drain(..hold_from);
                    }
                    break;
                }
                ParserState::Thinking => {
                    let tags = [TOK_THINK_END];
                    if let Some((pos, tag)) = find_earliest_tag(&self.pending, &tags) {
                        if pos > 0 {
                            out.push_reasoning(&self.pending[..pos]);
                        }
                        self.pending.drain(..pos + tag.len());
                        self.state = ParserState::Normal;
                        self.allow_leading_think_end_strip = false;
                        self.trim_leading_after_think = true;
                        continue;
                    }
                    let hold_from = find_strict_proper_prefix_suffix(&self.pending, &tags);
                    if hold_from > 0 {
                        out.push_reasoning(&self.pending[..hold_from]);
                        self.pending.drain(..hold_from);
                    }
                    break;
                }
                ParserState::InToolCall => {
                    let tags = [TOK_TOOL_CALL_END];
                    if let Some((pos, tag)) = find_earliest_tag(&self.pending, &tags) {
                        if pos > 0 {
                            self.tool_buf.push_str(&self.pending[..pos]);
                        }
                        self.pending.drain(..pos + tag.len());
                        let body = std::mem::take(&mut self.tool_buf);
                        if let Some(tc) = self.parse_tool_call_body(&body) {
                            self.emitted_tool_calls = true;
                            out.tool_calls.push(tc);
                        } else {
                            // Unparseable payload falls back to literal text without dropping data.
                            out.push_content(TOK_TOOL_CALL_START);
                            out.push_content(&body);
                            out.push_content(TOK_TOOL_CALL_END);
                        }
                        self.state = ParserState::Normal;
                        self.allow_leading_think_end_strip = false;
                        continue;
                    }
                    let hold_from = find_strict_proper_prefix_suffix(&self.pending, &tags);
                    if hold_from > 0 {
                        self.tool_buf.push_str(&self.pending[..hold_from]);
                        self.pending.drain(..hold_from);
                    }
                    break;
                }
            }
        }
    }

    fn drain_muse(&mut self, out: &mut ParsedDelta) {
        loop {
            if self.pending.is_empty() {
                break;
            }
            match &self.muse_state {
                MuseState::Header => {
                    if let Some(sep_pos) = self.pending.find(TOK_MUSE_MESSAGE) {
                        let before_sep = &self.pending[..sep_pos];
                        let bs_trimmed = before_sep.trim_start();
                        let bs_header_like = !bs_trimmed.contains(['\r', '\n'])
                            && (bs_trimmed.is_empty()
                                || bs_trimmed.starts_with(MUSE_ASSISTANT_START)
                                || bs_trimmed.starts_with("to=")
                                || MUSE_END_TAGS.iter().any(|t| bs_trimmed.starts_with(t)));
                        if bs_header_like {
                            if let Some((epos, end_tag)) =
                                find_earliest_tag(before_sep, &MUSE_END_TAGS)
                            {
                                self.pending.drain(..epos + end_tag.len());
                                continue;
                            }
                        }
                        let header_trimmed = before_sep.trim();
                        let is_header = !header_trimmed.contains(['\r', '\n'])
                            && (header_trimmed.is_empty()
                                || header_trimmed.starts_with(MUSE_ASSISTANT_START)
                                || header_trimmed.starts_with("to="));
                        if !is_header {
                            self.muse_state = MuseState::Content;
                            continue;
                        }
                        let after_start = header_trimmed
                            .strip_prefix(MUSE_ASSISTANT_START)
                            .map(str::trim_start)
                            .unwrap_or(header_trimmed);
                        let recipient = after_start
                            .strip_prefix("to=")
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        self.pending.drain(..sep_pos + TOK_MUSE_MESSAGE.len());
                        self.muse_state = match recipient.as_str() {
                            "" | "user" | "commentary" => MuseState::Content,
                            "self" => MuseState::Reasoning,
                            _ if !self.tool_parsing_enabled => MuseState::Content,
                            _ => {
                                self.tool_buf.clear();
                                MuseState::ToolBody { recipient }
                            }
                        };
                        continue;
                    }

                    let ws_len = self.pending.len() - self.pending.trim_start().len();
                    let prefix = &self.pending[ws_len..];
                    if prefix.is_empty() {
                        break;
                    }
                    let prefix_header_like = !prefix.contains(['\r', '\n'])
                        && (prefix.starts_with(MUSE_ASSISTANT_START)
                            || prefix.starts_with("to=")
                            || MUSE_END_TAGS.iter().any(|t| prefix.starts_with(t)));
                    if prefix_header_like {
                        if let Some((epos, end_tag)) = find_earliest_tag(prefix, &MUSE_END_TAGS) {
                            self.pending.drain(..ws_len + epos + end_tag.len());
                            continue;
                        }
                    }
                    let may_be_header = !prefix.contains(['\r', '\n'])
                        && (MUSE_ASSISTANT_START.starts_with(prefix)
                            || prefix.starts_with(MUSE_ASSISTANT_START)
                            || "to=".starts_with(prefix)
                            || prefix.starts_with("to=")
                            || TOK_MUSE_MESSAGE.starts_with(prefix)
                            || MUSE_END_TAGS.iter().any(|t| t.starts_with(prefix)));
                    if may_be_header {
                        break;
                    }
                    self.muse_state = MuseState::Content;
                    continue;
                }
                MuseState::Content => {
                    if let Some((pos, tag)) = find_earliest_tag(&self.pending, &MUSE_END_TAGS) {
                        if pos > 0 {
                            out.push_content(&self.pending[..pos]);
                        }
                        self.pending.drain(..pos + tag.len());
                        self.muse_state = MuseState::Header;
                        continue;
                    }
                    let hold_from =
                        find_strict_proper_prefix_suffix(&self.pending, &MUSE_END_TAGS);
                    if hold_from > 0 {
                        out.push_content(&self.pending[..hold_from]);
                        self.pending.drain(..hold_from);
                    }
                    break;
                }
                MuseState::Reasoning => {
                    if let Some((pos, tag)) = find_earliest_tag(&self.pending, &MUSE_END_TAGS) {
                        if pos > 0 {
                            out.push_reasoning(&self.pending[..pos]);
                        }
                        self.pending.drain(..pos + tag.len());
                        self.muse_state = MuseState::Header;
                        continue;
                    }
                    let hold_from =
                        find_strict_proper_prefix_suffix(&self.pending, &MUSE_END_TAGS);
                    if hold_from > 0 {
                        out.push_reasoning(&self.pending[..hold_from]);
                        self.pending.drain(..hold_from);
                    }
                    break;
                }
                MuseState::ToolBody { recipient } => {
                    if let Some((pos, tag)) = find_earliest_tag(&self.pending, &MUSE_END_TAGS) {
                        if pos > 0 {
                            self.tool_buf.push_str(&self.pending[..pos]);
                        }
                        self.pending.drain(..pos + tag.len());
                        let recip = recipient.clone();
                        let body = std::mem::take(&mut self.tool_buf);
                        self.flush_muse_tool_body(&recip, &body, out);
                        self.muse_state = MuseState::Header;
                        continue;
                    }
                    let hold_from =
                        find_strict_proper_prefix_suffix(&self.pending, &MUSE_END_TAGS);
                    if hold_from > 0 {
                        self.tool_buf.push_str(&self.pending[..hold_from]);
                        self.pending.drain(..hold_from);
                    }
                    break;
                }
            }
        }
    }

    fn flush_muse_tool_body(&mut self, recipient: &str, raw_body: &str, out: &mut ParsedDelta) {
        let parsed = parse_atem_calls(
            recipient,
            raw_body,
            &self.tools,
            self.forward_unknown_tools,
        );
        if parsed.is_empty() {
            out.push_content(raw_body);
            return;
        }
        for (name, args) in parsed {
            let idx = self.next_tool_index;
            self.next_tool_index += 1;
            let args_str = serde_json::to_string(&args).unwrap_or_else(|_| "{}".to_string());
            self.emitted_tool_calls = true;
            out.tool_calls.push(ToolCallDelta {
                index: idx,
                id: Some(format!("{}_{}", self.call_id_prefix, idx)),
                r#type: Some("function".to_string()),
                name: Some(name),
                arguments: args_str,
            });
        }
    }

    fn parse_tool_call_body(&mut self, raw_body: &str) -> Option<ToolCallDelta> {
        let trimmed = raw_body.trim();
        if trimmed.is_empty() {
            return None;
        }

        let parsed = match self.kind {
            ParserKind::Qwen3Coder => self.parse_xml_tool_call(trimmed).or_else(|| {
                self.toolcall_compat_mode
                    .then(|| self.parse_json_tool_call(trimmed))
                    .flatten()
            }),
            ParserKind::Qwen4 => self.parse_xml_tool_call(trimmed).or_else(|| {
                self.toolcall_compat_mode
                    .then(|| self.parse_json_tool_call(trimmed))
                    .flatten()
            }),
            ParserKind::MuseGlimmer => parse_atem_calls(
                "tool",
                trimmed,
                &self.tools,
                self.forward_unknown_tools,
            )
            .into_iter()
            .next(),
        }?;

        if !self.forward_unknown_tools
            && !self.tools.is_empty()
            && self.find_tool_schema(&parsed.0).is_none()
            && find_muse_tool_schema(&self.tools, &parsed.0).is_none()
        {
            tracing::debug!(
                tool_name = %parsed.0,
                "filtered undeclared tool call because SM75_TOOLCALL_FORWARD_UNKNOWN=0"
            );
            return None;
        }

        let idx = self.next_tool_index;
        self.next_tool_index += 1;
        let args_str = serde_json::to_string(&parsed.1).unwrap_or_else(|_| "{}".to_string());
        Some(ToolCallDelta {
            index: idx,
            id: Some(format!("{}_{}", self.call_id_prefix, idx)),
            r#type: Some("function".to_string()),
            name: Some(parsed.0),
            arguments: args_str,
        })
    }

    fn find_tool_schema(&self, fn_name: &str) -> Option<&Value> {
        self.tools
            .iter()
            .find(|t| t.function.name == fn_name)
            .map(|t| &t.function.parameters)
    }

    /// Parse Qwen4 JSON format: `{"name": "fn", "arguments": {...}}`.
    fn parse_json_tool_call(&self, trimmed: &str) -> Option<(String, Value)> {
        if !trimmed.starts_with('{') {
            return None;
        }
        let val: Value = serde_json::from_str(trimmed).ok()?;
        let obj = val.as_object()?;
        let name = obj.get("name")?.as_str()?.trim().to_string();
        if name.is_empty() {
            return None;
        }

        let raw_args = obj
            .get("arguments")
            .or_else(|| self.toolcall_compat_mode.then(|| obj.get("parameters")).flatten())
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));

        let mut args = match raw_args {
            Value::String(s) => serde_json::from_str::<Value>(&s)
                .unwrap_or_else(|_| Value::Object(Map::new())),
            other => other,
        };

        if let (Some(schema), Some(arg_map)) = (self.find_tool_schema(&name), args.as_object_mut()) {
            let props = schema.get("properties").and_then(Value::as_object);
            if let Some(props) = props {
                for (k, v) in arg_map.iter_mut() {
                    if let Some(prop_schema) = props.get(k) {
                        *v = coerce_json_value(v.clone(), prop_schema);
                    }
                }
            }
        }

        Some((name, args))
    }

    /// Zero-regex parser for Qwen3-Coder XML tool calls:
    /// `<function=name><parameter=k>v</parameter>...</function>`
    fn parse_xml_tool_call(&self, trimmed: &str) -> Option<(String, Value)> {
        if trimmed.starts_with('{') {
            return None;
        }
        const FN_PREFIX: &str = "<function=";
        const FN_END: &str = "</function>";
        const PARAM_PREFIX: &str = "<parameter=";
        const PARAM_END: &str = "</parameter>";

        let fn_start = trimmed.find(FN_PREFIX)?;
        let after_prefix = &trimmed[fn_start + FN_PREFIX.len()..];
        let name_end = after_prefix.find('>')?;
        let fn_name = after_prefix[..name_end].trim().to_string();
        if fn_name.is_empty() {
            return None;
        }

        let after_header = &after_prefix[name_end + 1..];
        let body = match after_header.find(FN_END) {
            Some(end_pos) => &after_header[..end_pos],
            None => after_header,
        };

        let schema_props = self
            .find_tool_schema(&fn_name)
            .and_then(|s| s.get("properties"))
            .and_then(Value::as_object);

        let mut args = Map::new();
        let mut cursor = body;
        while let Some(p_start) = cursor.find(PARAM_PREFIX) {
            let after_p = &cursor[p_start + PARAM_PREFIX.len()..];
            let Some(key_end) = after_p.find('>') else {
                break;
            };
            let param_key = after_p[..key_end].trim().to_string();
            let after_key = &after_p[key_end + 1..];
            let (raw_val, next_cursor) = match after_key.find(PARAM_END) {
                Some(v_end) => (&after_key[..v_end], &after_key[v_end + PARAM_END.len()..]),
                None => (after_key, ""),
            };
            let unwrapped = strip_single_edge_newlines(raw_val);
            let prop_schema = schema_props.and_then(|p| p.get(&param_key));
            let coerced = coerce_xml_param_value(unwrapped, prop_schema);
            args.insert(param_key, coerced);
            cursor = next_cursor;
        }

        Some((fn_name, Value::Object(args)))
    }
}

/// Strip at most one leading `\r?\n` and at most one trailing `\r?\n` from XML parameter bodies.
fn strip_single_edge_newlines(s: &str) -> &str {
    let s = s
        .strip_prefix("\r\n")
        .or_else(|| s.strip_prefix('\n'))
        .unwrap_or(s);
    s.strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s)
}

fn unescape_xml_attr(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp..];
        if let Some(rem) = after.strip_prefix("&amp;") {
            out.push('&');
            rest = rem;
        } else if let Some(rem) = after.strip_prefix("&lt;") {
            out.push('<');
            rest = rem;
        } else if let Some(rem) = after.strip_prefix("&gt;") {
            out.push('>');
            rest = rem;
        } else if let Some(rem) = after.strip_prefix("&quot;") {
            out.push('"');
            rest = rem;
        } else if let Some(rem) = after.strip_prefix("&#39;") {
            out.push('\'');
            rest = rem;
        } else {
            out.push('&');
            rest = &after[1..];
        }
    }
    out.push_str(rest);
    out
}

fn parse_atem_open_name<'a>(input: &'a str, tag_open: &str) -> Option<(String, &'a str)> {
    let rest = input.strip_prefix(tag_open)?;
    let ws_stripped = rest.trim_start();
    if ws_stripped.len() == rest.len() {
        return None;
    }
    let after_attr = ws_stripped.strip_prefix("name=\"")?;
    let quote_end = after_attr.find('"')?;
    let raw_name = &after_attr[..quote_end];
    if raw_name.is_empty() {
        return None;
    }
    let after_quote = &after_attr[quote_end + 1..];
    let after_gt = after_quote.strip_prefix('>')?;
    Some((unescape_xml_attr(raw_name), after_gt))
}

fn find_muse_tool_schema<'a>(
    tools: &'a [ToolDefinition],
    fn_name: &str,
) -> Option<&'a Value> {
    for tool in tools {
        if tool.r#type == "namespace" {
            let Some(ns_name) = tool.extra.get("name").and_then(Value::as_str) else {
                continue;
            };
            let prefix = format!("{ns_name}.");
            let Some(member_name) = fn_name.strip_prefix(&prefix) else {
                continue;
            };
            if let Some(members) = tool.extra.get("tools").and_then(Value::as_array) {
                for m in members {
                    let mfn = m.get("function").unwrap_or(m);
                    if mfn.get("name").and_then(Value::as_str) == Some(member_name) {
                        return mfn.get("parameters");
                    }
                }
            }
        } else if tool.function.name == fn_name {
            return Some(&tool.function.parameters);
        }
    }
    None
}

fn has_declared_muse_tools(tools: &[ToolDefinition]) -> bool {
    !tools.is_empty()
}

fn resolve_schema_ref<'a>(mut schema: &'a Value, root: &'a Value) -> &'a Value {
    for _ in 0..8 {
        let Some(ref_path) = schema.get("$ref").and_then(Value::as_str) else {
            break;
        };
        let Some(ptr) = ref_path.strip_prefix('#') else {
            break;
        };
        let Some(target) = root.pointer(ptr) else {
            break;
        };
        schema = target;
    }
    schema
}

/// Zero-regex parser for Muse-Glimmer `<atem:function_calls>` blocks.
///
/// Mirrors official `fastllm_muse_tool_parser.py`:
/// - Parameter values are NOT parsed as XML and preserve raw spaces, newlines, and `<`/`>`/`&`.
/// - Only valid `<atem:invoke name="...">` + `<atem:parameter name="...">...</atem:parameter>`
///   blocks matching `recipient` (or any declared tool when `recipient == "tool"`) are returned.
fn parse_atem_calls(
    recipient: &str,
    raw_body: &str,
    tools: &[ToolDefinition],
    forward_unknown_tools: bool,
) -> Vec<(String, Value)> {
    let trimmed = raw_body.trim_start();
    let Some(after_start) = trimmed.strip_prefix(ATEM_CALLS_START) else {
        return Vec::new();
    };
    let Some(end_pos) = after_start.find(ATEM_CALLS_END) else {
        return Vec::new();
    };
    let trailing = &after_start[end_pos + ATEM_CALLS_END.len()..];
    if !trailing.trim().is_empty() {
        return Vec::new();
    }

    let check_schemas = has_declared_muse_tools(tools);
    let mut block = &after_start[..end_pos];
    let mut calls = Vec::new();

    while !block.trim().is_empty() {
        block = block.trim_start();
        let Some((name, after_open)) = parse_atem_open_name(block, ATEM_INVOKE_OPEN) else {
            return Vec::new();
        };
        let Some(inv_end) = after_open.find(ATEM_INVOKE_END) else {
            return Vec::new();
        };
        let inv_body = &after_open[..inv_end];
        block = &after_open[inv_end + ATEM_INVOKE_END.len()..];

        let recipient_ok = recipient == "tool"
            || name == recipient
            || name
                .strip_prefix(recipient)
                .map_or(false, |rest| rest.starts_with('.'));
        if !recipient_ok {
            return Vec::new();
        }
        let mut resolved_name = name;
        let mut schema_opt = find_muse_tool_schema(tools, &resolved_name);
        if schema_opt.is_none() {
            let bytes = resolved_name.as_bytes();
            if bytes.len() % 2 == 1 {
                let mid = bytes.len() / 2;
                if bytes[mid] == b'.' && resolved_name[..mid] == resolved_name[mid + 1..] {
                    let folded = resolved_name[..mid].to_string();
                    if let Some(folded_schema) = find_muse_tool_schema(tools, &folded) {
                        resolved_name = folded;
                        schema_opt = Some(folded_schema);
                    }
                }
            }
        }
        if check_schemas && !forward_unknown_tools && schema_opt.is_none() {
            return Vec::new();
        }
        let empty_root = Value::Object(Map::new());
        let root_schema = schema_opt.unwrap_or(&empty_root);
        let props = root_schema.get("properties").and_then(Value::as_object);

        let mut args = Map::new();
        let mut pcursor = inv_body;
        while !pcursor.trim().is_empty() {
            pcursor = pcursor.trim_start();
            let Some((param_name, after_popen)) = parse_atem_open_name(pcursor, ATEM_PARAM_OPEN)
            else {
                return Vec::new();
            };
            let Some(p_end) = after_popen.find(ATEM_PARAM_END) else {
                return Vec::new();
            };
            let raw_val = &after_popen[..p_end];
            pcursor = &after_popen[p_end + ATEM_PARAM_END.len()..];
            if args.contains_key(&param_name) {
                return Vec::new();
            }
            let resolved = props
                .and_then(|p| p.get(&param_name))
                .map(|s| resolve_schema_ref(s, root_schema));
            args.insert(param_name, coerce_xml_param_value(raw_val, resolved));
        }

        calls.push((resolved_name, Value::Object(args)));
    }

    calls
}

fn find_earliest_tag<'a>(haystack: &str, tags: &[&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &tag in tags {
        if let Some(pos) = haystack.find(tag) {
            match best {
                Some((best_pos, _)) if pos >= best_pos => {}
                _ => best = Some((pos, tag)),
            }
        }
    }
    best
}

#[inline]
fn is_strict_proper_prefix(candidate: &[u8], tag: &[u8]) -> bool {
    !candidate.is_empty() && candidate.len() < tag.len() && tag.starts_with(candidate)
}

/// Return the byte offset in `s` before which all bytes are guaranteed NOT to start any
/// strict proper prefix of `tags` (`0 < suffix.len() < tag.len()` and `tag.starts_with(suffix)`).
/// Every tag begins with ASCII `'<'`, which never appears as a UTF-8 continuation byte.
fn find_strict_proper_prefix_suffix(s: &str, tags: &[&str]) -> usize {
    let max_prefix_len = tags
        .iter()
        .map(|t| t.len().saturating_sub(1))
        .max()
        .unwrap_or(0);
    if max_prefix_len == 0 || s.is_empty() {
        return s.len();
    }
    let bytes = s.as_bytes();
    let scan_start = bytes.len().saturating_sub(max_prefix_len);
    for idx in scan_start..bytes.len() {
        if bytes[idx] != b'<' {
            continue;
        }
        let suffix = &bytes[idx..];
        if tags
            .iter()
            .any(|t| is_strict_proper_prefix(suffix, t.as_bytes()))
        {
            return idx;
        }
    }
    s.len()
}

fn extract_schema_types(schema: &Value) -> Vec<&str> {
    let mut out = Vec::new();
    if let Some(t) = schema.get("type") {
        if let Some(s) = t.as_str() {
            out.push(s);
        } else if let Some(arr) = t.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    out.push(s);
                }
            }
        }
    }
    for branch_key in ["anyOf", "oneOf"] {
        if let Some(arr) = schema.get(branch_key).and_then(Value::as_array) {
            for item in arr {
                if let Some(s) = item.get("type").and_then(Value::as_str) {
                    if !out.contains(&s) {
                        out.push(s);
                    }
                }
            }
        }
    }
    out
}

/// Coerce an XML string parameter according to its JSON Schema (supports int/float/bool/object/array/null/string).
pub fn coerce_xml_param_value(raw: &str, schema: Option<&Value>) -> Value {
    let trimmed = raw.trim();
    if let Some(schema) = schema {
        let types = extract_schema_types(schema);
        if !types.is_empty() {
            // Check null first if nullable and explicitly null/empty.
            if types.contains(&"null")
                && (trimmed.eq_ignore_ascii_case("null") || trimmed.eq_ignore_ascii_case("none"))
            {
                return Value::Null;
            }
            for &ty in &types {
                match ty {
                    "integer" => {
                        if let Ok(v) = trimmed.parse::<i64>() {
                            return Value::Number(Number::from(v));
                        }
                        if let Ok(v) = trimmed.parse::<u64>() {
                            return Value::Number(Number::from(v));
                        }
                        if let Ok(f) = trimmed.parse::<f64>() {
                            if f.is_finite() && f.fract() == 0.0 {
                                return Value::Number(Number::from(f as i64));
                            }
                        }
                    }
                    "number" => {
                        if let Ok(f) = trimmed.parse::<f64>() {
                            if let Some(num) = Number::from_f64(f) {
                                return Value::Number(num);
                            }
                        }
                    }
                    "boolean" => match trimmed.to_ascii_lowercase().as_str() {
                        "true" | "1" | "yes" => return Value::Bool(true),
                        "false" | "0" | "no" => return Value::Bool(false),
                        _ => {}
                    },
                    "object" => {
                        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(trimmed) {
                            return Value::Object(map);
                        }
                    }
                    "array" => {
                        if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(trimmed) {
                            return Value::Array(arr);
                        }
                    }
                    "string" => {
                        return Value::String(raw.to_string());
                    }
                    "null" => {}
                    _ => {}
                }
            }
            return Value::String(raw.to_string());
        }
    }

    // Untyped fallback heuristic when no schema is supplied.
    if trimmed.eq_ignore_ascii_case("true") {
        return Value::Bool(true);
    }
    if trimmed.eq_ignore_ascii_case("false") {
        return Value::Bool(false);
    }
    if trimmed.eq_ignore_ascii_case("null") {
        return Value::Null;
    }
    if (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
    {
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            return v;
        }
    }
    if let Ok(i) = trimmed.parse::<i64>() {
        return Value::Number(Number::from(i));
    }
    if let Ok(f) = trimmed.parse::<f64>() {
        if let Some(num) = Number::from_f64(f) {
            return Value::Number(num);
        }
    }
    Value::String(raw.to_string())
}

/// Coerce stringified JSON values against a JSON Schema (e.g. `"42"` -> `42` for `"integer"`).
fn coerce_json_value(val: Value, schema: &Value) -> Value {
    match val {
        Value::String(s) => coerce_xml_param_value(&s, Some(schema)),
        Value::Object(mut map) => {
            if let Some(props) = schema.get("properties").and_then(Value::as_object) {
                for (k, v) in map.iter_mut() {
                    if let Some(ps) = props.get(k) {
                        let taken = std::mem::replace(v, Value::Null);
                        *v = coerce_json_value(taken, ps);
                    }
                }
            }
            Value::Object(map)
        }
        Value::Array(arr) => {
            if let Some(item_schema) = schema.get("items") {
                Value::Array(
                    arr.into_iter()
                        .map(|x| coerce_json_value(x, item_schema))
                        .collect(),
                )
            } else {
                Value::Array(arr)
            }
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect_stream(parser: &mut StreamOutputParser, chunks: &[&str]) -> (String, String, Vec<ToolCallDelta>) {
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut calls = Vec::new();
        for ch in chunks {
            let d = parser.feed(ch);
            if let Some(c) = d.content {
                content.push_str(&c);
            }
            if let Some(r) = d.reasoning_content {
                reasoning.push_str(&r);
            }
            calls.extend(d.tool_calls);
        }
        let tail = parser.finish();
        if let Some(c) = tail.content {
            content.push_str(&c);
        }
        if let Some(r) = tail.reasoning_content {
            reasoning.push_str(&r);
        }
        calls.extend(tail.tool_calls);
        (content, reasoning, calls)
    }

    #[test]
    fn strict_proper_prefix_flushes_immediately_without_over_buffering() {
        let tags = [TOK_THINK_START, TOK_TOOL_CALL_START];
        assert_eq!(find_strict_proper_prefix_suffix("hello world", &tags), 11);
        assert_eq!(find_strict_proper_prefix_suffix("a<p>b</p>", &tags), 9);
        assert_eq!(find_strict_proper_prefix_suffix("a<think>", &tags), 8);
        assert_eq!(find_strict_proper_prefix_suffix("foo<thi<t", &tags), 7);
        assert_eq!(find_strict_proper_prefix_suffix("foo<<<<", &tags), 6);
        assert_eq!(find_strict_proper_prefix_suffix("中文<th", &tags), "中文".len());

        // Non-matching tag-like prefix flushes immediately with zero delay.
        let mut p = StreamOutputParser::new(ParserKind::Qwen4, Vec::new());
        let d1 = p.feed("Answer: <div");
        assert_eq!(d1.content.as_deref(), Some("Answer: <div"));

        // Strict proper prefix holds only `<th`, then releases `<the` on mismatch.
        let d2 = p.feed(" x <th");
        assert_eq!(d2.content.as_deref(), Some(" x "));
        let d3 = p.feed("e end");
        assert_eq!(d3.content.as_deref(), Some("<the end"));

        // Inside normal mode after content started, `</t` is NOT buffered.
        let d4 = p.feed(" </t");
        assert_eq!(d4.content.as_deref(), Some(" </t"));
        assert!(p.finish().is_empty());

        // Inside Thinking mode, `1 < 2` flushes immediately while trailing `</th` waits.
        let mut pt = StreamOutputParser::new(ParserKind::Qwen4, Vec::new()).with_initial_thinking(true);
        assert_eq!(pt.feed("1 < 2 ").reasoning_content.as_deref(), Some("1 < 2 "));
        assert_eq!(pt.feed("x</th").reasoning_content.as_deref(), Some("x"));
        assert_eq!(pt.feed("e y").reasoning_content.as_deref(), Some("</the y"));
        assert_eq!(pt.feed("</think").reasoning_content, None);
        assert_eq!(pt.feed(">\n\nOk").content.as_deref(), Some("Ok"));
    }

    #[test]
    fn orphan_leading_think_end_stripped_without_harming_literal_prose() {
        // 1. Direct orphan leading `</think>` with newlines.
        let mut p1 = StreamOutputParser::new(ParserKind::Qwen4, Vec::new());
        let (c1, r1, _) = collect_stream(&mut p1, &["</think>\n\nHello!"]);
        assert_eq!(c1, "Hello!");
        assert!(r1.is_empty());

        // 2. Whitespace + split orphan leading `</think>` across arbitrary chunk boundaries.
        let mut p2 = StreamOutputParser::new(ParserKind::Qwen4, Vec::new());
        let (c2, r2, _) = collect_stream(&mut p2, &["  \n", "<", "/t", "hi", "nk>", "\n", "Answer"]);
        assert_eq!(c2, "Answer");
        assert!(r2.is_empty());

        // 3. Only the single orphan leading `</think>` is stripped; subsequent literal is kept.
        let mut p3 = StreamOutputParser::new(ParserKind::Qwen4, Vec::new());
        let (c3, r3, _) = collect_stream(&mut p3, &["</think></think> kept"]);
        assert_eq!(c3, "</think> kept");
        assert!(r3.is_empty());

        // 4. Literal `</think>` in prose, quotes, code fences, or non-ASCII text is preserved.
        for sample in [
            "Use </think> to close reasoning.",
            "\"</think>\"",
            "```xml\n</think>\n```",
            "你好</think>世界",
            "  \"</think>\"",
        ] {
            let mut p = StreamOutputParser::new(ParserKind::Qwen4, Vec::new());
            let (c, r, _) = collect_stream(&mut p, &[sample]);
            assert_eq!(c, sample, "literal prose must not lose </think>: {sample}");
            assert!(r.is_empty());
        }

        // 5. After a real `<think>...</think>`, literal `</think>` in body is preserved.
        let mut p5 = StreamOutputParser::new(ParserKind::Qwen4, Vec::new());
        let (c5, r5, _) = collect_stream(&mut p5, &["<think>plan</think>\nExplain </think> tag."]);
        assert_eq!(r5, "plan");
        assert_eq!(c5, "Explain </think> tag.");

        // 6. False-start whitespace + `<div` keeps leading whitespace intact.
        let mut p6 = StreamOutputParser::new(ParserKind::Qwen4, Vec::new());
        let (c6, r6, _) = collect_stream(&mut p6, &["  ", "</", "div>ok"]);
        assert_eq!(c6, "  </div>ok");
        assert!(r6.is_empty());

        // 7. Whitespace-only or partial orphan at EOF flushes without dropping data.
        let mut p7 = StreamOutputParser::new(ParserKind::Qwen4, Vec::new());
        let (c7, _, _) = collect_stream(&mut p7, &["  "]);
        assert_eq!(c7, "  ");
        let mut p8 = StreamOutputParser::new(ParserKind::Qwen4, Vec::new());
        let (c8, _, _) = collect_stream(&mut p8, &["</think"]);
        assert_eq!(c8, "</think");

        // 8. Standalone `</think>` emits nothing cleanly.
        let mut p9 = StreamOutputParser::new(ParserKind::Qwen4, Vec::new());
        let (c9, r9, _) = collect_stream(&mut p9, &["</think>\n\n"]);
        assert!(c9.is_empty());
        assert!(r9.is_empty());

        // 9. `with_initial_thinking(true)` disables orphan strip so close tag ends thinking normally.
        let mut p10 = StreamOutputParser::new(ParserKind::Qwen4, Vec::new()).with_initial_thinking(true);
        let (c10, r10, _) = collect_stream(&mut p10, &["</think>\n42"]);
        assert!(r10.is_empty());
        assert_eq!(c10, "42");
    }

    #[test]
    fn qwen4_xml_first_and_json_fallback_parsing() {
        let tools = vec![
            ToolDefinition::function(
                "get_weather",
                "Get weather",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                        "meta": {"type": "object"}
                    }
                }),
            ),
            ToolDefinition::function(
                "write_snippet",
                "Write code snippet",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "code": {"type": "string"}
                    }
                }),
            ),
        ];
        let mut parser = StreamOutputParser::new(ParserKind::Qwen4, tools);
        let (content, reasoning, calls) = collect_stream(
            &mut parser,
            &[
                "<think>call tools</think>",
                "<tool_",
                "call>\n<function=get_weather>\n<parameter=city>\n上海\n</parameter>\n",
                "<parameter=days>\n3\n</parameter>\n<parameter=meta>\n{\"unit\": \"c\"}\n</parameter>\n</function>\n</tool_call>",
                "<tool_call>\n{\"name\": \"write_snippet\", \"arguments\": {\"code\": \"<function=demo>\\n</function>\"}}\n</tool_call>",
                "<tool_call>\n<function=write_snippet>\n<parameter=code>\n\n</parameter>\n</function>\n</tool_call>",
            ],
        );
        assert!(content.is_empty());
        assert_eq!(reasoning, "call tools");
        assert!(parser.has_tool_calls());
        assert_eq!(calls.len(), 3);

        // 1. XML tool call parsed first with schema coercion.
        assert_eq!(calls[0].index, 0);
        assert_eq!(calls[0].id.as_deref(), Some("call_sm75_0"));
        assert_eq!(calls[0].name.as_deref(), Some("get_weather"));
        let args0: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args0["city"], serde_json::json!("上海"));
        assert_eq!(args0["days"], serde_json::json!(3));
        assert_eq!(args0["meta"], serde_json::json!({"unit": "c"}));

        // 2. JSON fallback still works even when a string argument contains `<function=...>`.
        assert_eq!(calls[1].index, 1);
        assert_eq!(calls[1].id.as_deref(), Some("call_sm75_1"));
        assert_eq!(calls[1].name.as_deref(), Some("write_snippet"));
        let args1: Value = serde_json::from_str(&calls[1].arguments).unwrap();
        assert_eq!(args1["code"], serde_json::json!("<function=demo>\n</function>"));

        // 3. Empty XML parameter body decodes to empty string.
        assert_eq!(calls[2].index, 2);
        assert_eq!(calls[2].name.as_deref(), Some("write_snippet"));
        let args2: Value = serde_json::from_str(&calls[2].arguments).unwrap();
        assert_eq!(args2["code"], serde_json::json!(""));
    }

    #[test]
    fn with_tool_parsing_false_passes_tool_call_tags_through_verbatim() {
        let mut parser =
            StreamOutputParser::new(ParserKind::Qwen4, Vec::new()).with_tool_parsing(false);
        let d1 = parser.feed("<think>explain</think>\nExample: <to");
        assert_eq!(d1.reasoning_content.as_deref(), Some("explain"));
        assert_eq!(d1.content.as_deref(), Some("Example: <to"));
        assert!(d1.tool_calls.is_empty());

        let d2 = parser.feed("ol_call>\n<function=run>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>");
        assert_eq!(
            d2.content.as_deref(),
            Some("ol_call>\n<function=run>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>")
        );
        assert!(d2.tool_calls.is_empty());
        assert!(parser.finish().is_empty());
        assert!(!parser.has_tool_calls());

        // Re-enabling restores interception.
        let mut enabled =
            StreamOutputParser::new(ParserKind::Qwen4, Vec::new()).with_tool_parsing(true);
        let (_, _, calls) = collect_stream(
            &mut enabled,
            &["<tool_call>\n<function=ping>\n</function>\n</tool_call>"],
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name.as_deref(), Some("ping"));
    }

    #[test]
    fn muse_glimmer_serde_name() {
        let j = serde_json::to_string(&ParserKind::MuseGlimmer).unwrap();
        assert_eq!(j, "\"muse_glimmer\"");
        let parsed: ParserKind = serde_json::from_str("\"muse_glimmer\"").unwrap();
        assert_eq!(parsed, ParserKind::MuseGlimmer);
    }

    #[test]
    fn muse_glimmer_streaming_char_by_char_self_commentary_parallel_atem_and_user() {
        let tools = vec![
            ToolDefinition::function(
                "get_weather",
                "Weather",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                        "verbose": {"type": "boolean"},
                        "opts": {"type": "object"},
                        "tags": {"type": "array", "items": {"type": "string"}}
                    }
                }),
            ),
            ToolDefinition::function(
                "run_check",
                "Check expression",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "expr": {"type": "string"},
                        "notes": {"type": "string"},
                        "code": {"type": "string"}
                    }
                }),
            ),
        ];

        let payload = concat!(
            "<|start|>assistant to=self<|message|>Need weather and check expr.<|eom|>",
            "<|start|>assistant to=commentary<|message|>Checking now...<|eom|>",
            "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">  Tokyo  </atem:parameter>\n",
            "<atem:parameter name=\"days\">3</atem:parameter>\n",
            "<atem:parameter name=\"verbose\">true</atem:parameter>\n",
            "<atem:parameter name=\"opts\">{\"unit\": \"c\"}</atem:parameter>\n",
            "<atem:parameter name=\"tags\">[\"jp\", \"now\"]</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eom|>",
            "<|start|>assistant to=run_check<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"run_check\">\n",
            "<atem:parameter name=\"expr\">a < b && c > d</atem:parameter>\n",
            "<atem:parameter name=\"notes\">line 1\n  line 2\n</atem:parameter>\n",
            "<atem:parameter name=\"code\">0042</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eom|>",
            "<|start|>assistant to=user<|message|>All done!<|end_of_text|>"
        );

        let mut parser = StreamOutputParser::new(ParserKind::MuseGlimmer, tools);
        let chunks: Vec<String> = payload.chars().map(|c| c.to_string()).collect();
        let chunk_refs: Vec<&str> = chunks.iter().map(String::as_str).collect();
        let (content, reasoning, calls) = collect_stream(&mut parser, &chunk_refs);

        assert_eq!(reasoning, "Need weather and check expr.");
        assert_eq!(content, "Checking now...All done!");
        assert!(parser.has_tool_calls());
        assert_eq!(calls.len(), 2);

        assert_eq!(calls[0].index, 0);
        assert_eq!(calls[0].name.as_deref(), Some("get_weather"));
        let args0: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args0["city"], "  Tokyo  ");
        assert_eq!(args0["days"], 3);
        assert_eq!(args0["verbose"], true);
        assert_eq!(args0["opts"], serde_json::json!({"unit": "c"}));
        assert_eq!(args0["tags"], serde_json::json!(["jp", "now"]));

        assert_eq!(calls[1].index, 1);
        assert_eq!(calls[1].name.as_deref(), Some("run_check"));
        let args1: Value = serde_json::from_str(&calls[1].arguments).unwrap();
        assert_eq!(args1["expr"], "a < b && c > d");
        assert_eq!(args1["notes"], "line 1\n  line 2\n");
        assert_eq!(args1["code"], "0042");
    }

    #[test]
    fn muse_glimmer_prefilled_header_and_literal_atem_to_user() {
        // 1. Prompt prefilled with `<|start|>assistant`: first chunk starts with ` to=self<|message|>`.
        let mut p1 = StreamOutputParser::new(ParserKind::MuseGlimmer, Vec::new());
        let (c1, r1, t1) = collect_stream(
            &mut p1,
            &[
                " to=se",
                "lf<|mess",
                "age|>Think<|eo",
                "m|><|start|>assistant to=us",
                "er<|message|>Example: <atem:function_calls><atem:invoke name=\"x\"></atem:invoke></atem:function_calls><|eot|>",
            ],
        );
        assert_eq!(r1, "Think");
        assert_eq!(
            c1,
            "Example: <atem:function_calls><atem:invoke name=\"x\"></atem:invoke></atem:function_calls>"
        );
        assert!(t1.is_empty());
        assert!(!p1.has_tool_calls());

        // 2. Prompt prefilled through ` to=user<|message|>`: plain text starts immediately.
        let mut p2 = StreamOutputParser::new(ParserKind::MuseGlimmer, Vec::new());
        let d_first = p2.feed("Today is sunny.");
        assert_eq!(d_first.content.as_deref(), Some("Today is sunny."));
        let d_end = p2.feed("<|eot|>");
        assert!(d_end.is_empty());
        assert!(p2.finish().is_empty());

        // 3. Lowercase "tod..." false-prefix releases immediately after mismatch.
        let mut p3 = StreamOutputParser::new(ParserKind::MuseGlimmer, Vec::new());
        assert!(p3.feed("to").is_empty());
        assert_eq!(p3.feed("day").content.as_deref(), Some("today"));
        assert!(p3.finish().is_empty());

        // 4. Prefilled ` to=user<|message|>` flushes clean content.
        let mut p4 = StreamOutputParser::new(ParserKind::MuseGlimmer, Vec::new());
        let (c4, r4, t4) = collect_stream(&mut p4, &[" to=user<|message|>Fast answer<|eot|>"]);
        assert_eq!(c4, "Fast answer");
        assert!(r4.is_empty());
        assert!(t4.is_empty());

        // 5. Mismatched recipient vs `<atem:invoke name="...">` falls back to literal text.
        let mut p5 = StreamOutputParser::new(ParserKind::MuseGlimmer, Vec::new());
        let (c5, _, t5) = collect_stream(
            &mut p5,
            &["<|start|>assistant to=foo<|message|><atem:function_calls><atem:invoke name=\"bar\"></atem:invoke></atem:function_calls><|eot|>"],
        );
        assert!(t5.is_empty());
        assert!(c5.contains("<atem:invoke name=\"bar\">"));
    }

    #[test]
    fn muse_glimmer_namespace_tool_and_generic_tool_recipient() {
        let mut ns_extra = serde_json::Map::new();
        ns_extra.insert("name".to_string(), serde_json::json!("math"));
        ns_extra.insert(
            "tools".to_string(),
            serde_json::json!([
                {
                    "name": "add",
                    "parameters": {
                        "type": "object",
                        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}
                    }
                }
            ]),
        );
        let ns_tool = ToolDefinition {
            r#type: "namespace".to_string(),
            function: crate::chat::ToolFunctionSpec {
                name: String::new(),
                description: None,
                parameters: serde_json::json!({}),
                extra: serde_json::Map::new(),
            },
            extra: ns_extra,
        };
        let mut parser = StreamOutputParser::new(ParserKind::MuseGlimmer, vec![ns_tool]);
        let (content, _, calls) = collect_stream(
            &mut parser,
            &["<|start|>assistant to=tool<|message|><atem:function_calls><atem:invoke name=\"math.add\"><atem:parameter name=\"a\">7</atem:parameter><atem:parameter name=\"b\">5</atem:parameter></atem:invoke></atem:function_calls><|eot|>"],
        );
        assert!(content.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name.as_deref(), Some("math.add"));
        let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args["a"], 7);
        assert_eq!(args["b"], 5);
    }

    #[test]
    fn muse_glimmer_rework_initial_content_newline_to_truncated_header_and_folding() {
        // (a) with_initial_muse_content(true) emits leading "to=..." / "to" verbatim immediately.
        let mut p_init = StreamOutputParser::new(ParserKind::MuseGlimmer, Vec::new())
            .with_initial_muse_content(true);
        assert_eq!(p_init.feed("to").content.as_deref(), Some("to"));
        assert_eq!(p_init.feed("=x\nline2<|eot|>").content.as_deref(), Some("=x\nline2"));
        assert!(p_init.finish().is_empty());

        // (a) In Header mode, content starting with "to=" containing a newline is NOT swallowed by end tags.
        let mut p_nl = StreamOutputParser::new(ParserKind::MuseGlimmer, Vec::new());
        let (c_nl, r_nl, t_nl) = collect_stream(&mut p_nl, &["to=alice\nhello<|eot|>"]);
        assert_eq!(c_nl, "to=alice\nhello");
        assert!(r_nl.is_empty());
        assert!(t_nl.is_empty());

        // (b) Truncated "to=..." / " to=..." header fragment at EOF is suppressed in Header mode.
        for frag in ["to=", "to=get_wea", " to=us", "to"] {
            let mut p_eof = StreamOutputParser::new(ParserKind::MuseGlimmer, Vec::new());
            let (c_eof, r_eof, t_eof) = collect_stream(&mut p_eof, &[frag]);
            assert!(c_eof.is_empty(), "expected fragment {frag:?} suppressed, got {c_eof:?}");
            assert!(r_eof.is_empty());
            assert!(t_eof.is_empty());
        }

        // (c) Duplicate-name folding `X.X -> X` when schema has `X` only, plus namespace prefix recipient.
        let tools = vec![ToolDefinition::function(
            "get_weather",
            "Weather",
            serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}}
            }),
        )];
        let mut p_fold = StreamOutputParser::new(ParserKind::MuseGlimmer, tools.clone());
        let (c_fold, _, calls_fold) = collect_stream(
            &mut p_fold,
            &["<|start|>assistant to=get_weather.get_weather<|message|><atem:function_calls><atem:invoke name=\"get_weather.get_weather\"><atem:parameter name=\"city\">Paris</atem:parameter></atem:invoke></atem:function_calls><|eot|>"],
        );
        assert!(c_fold.is_empty());
        assert_eq!(calls_fold.len(), 1);
        assert_eq!(calls_fold[0].name.as_deref(), Some("get_weather"));

        // (c) Namespace prefix recipient `math` allows `math.add`.
        let mut ns_extra = serde_json::Map::new();
        ns_extra.insert("name".to_string(), serde_json::json!("math"));
        ns_extra.insert(
            "tools".to_string(),
            serde_json::json!([
                {
                    "name": "add",
                    "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}
                }
            ]),
        );
        let ns_tool = ToolDefinition {
            r#type: "namespace".to_string(),
            function: crate::chat::ToolFunctionSpec {
                name: String::new(),
                description: None,
                parameters: serde_json::json!({}),
                extra: serde_json::Map::new(),
            },
            extra: ns_extra,
        };
        let mut p_ns = StreamOutputParser::new(ParserKind::MuseGlimmer, vec![ns_tool]);
        let (c_ns, _, calls_ns) = collect_stream(
            &mut p_ns,
            &["<|start|>assistant to=math<|message|><atem:function_calls><atem:invoke name=\"math.add\"><atem:parameter name=\"a\">9</atem:parameter></atem:invoke></atem:function_calls><|eot|>"],
        );
        assert!(c_ns.is_empty());
        assert_eq!(calls_ns.len(), 1);
        assert_eq!(calls_ns[0].name.as_deref(), Some("math.add"));
    }

    #[test]
    fn toolcall_env_bool_parser_defaults_and_overrides() {
        assert!(parse_toolcall_env_bool(None, true));
        assert!(!parse_toolcall_env_bool(None, false));
        assert!(parse_toolcall_env_bool(Some(""), true));
        assert!(parse_toolcall_env_bool(Some("unknown"), true));
        for truthy in ["1", "true", "TRUE", " on ", "yes"] {
            assert!(parse_toolcall_env_bool(Some(truthy), false), "failed for {truthy:?}");
        }
        for falsy in ["0", "false", "FALSE", " off ", "no"] {
            assert!(!parse_toolcall_env_bool(Some(falsy), true), "failed for {falsy:?}");
        }
    }

    #[test]
    fn toolcall_forward_unknown_and_compat_mode_guards() {
        let declared = vec![ToolDefinition::function(
            "get_weather",
            "Weather",
            serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}}
            }),
        )];
        let unknown_xml =
            "<tool_call>\n<function=mystery_tool>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>";
        let unknown_json =
            r#"<tool_call>{"name":"mystery_tool","parameters":{"city":"SF"}}</tool_call>"#;
        let known_json =
            r#"<tool_call>{"name":"get_weather","parameters":{"city":"SF"}}</tool_call>"#;

        // 1. Default / =1: forwards unknown XML & legacy JSON ("parameters" alias) tools.
        let mut p_fwd = StreamOutputParser::new(ParserKind::Qwen4, declared.clone())
            .with_forward_unknown_tools(true)
            .with_toolcall_compat_mode(true);
        assert!(p_fwd.forward_unknown_tools());
        assert!(p_fwd.toolcall_compat_mode());
        let (c_fwd, _, calls_fwd) =
            collect_stream(&mut p_fwd, &[unknown_xml, unknown_json]);
        assert!(c_fwd.is_empty());
        assert_eq!(calls_fwd.len(), 2);
        assert_eq!(calls_fwd[0].name.as_deref(), Some("mystery_tool"));
        assert_eq!(calls_fwd[1].name.as_deref(), Some("mystery_tool"));
        assert_eq!(
            serde_json::from_str::<Value>(&calls_fwd[1].arguments).unwrap()["city"],
            "SF"
        );

        // 2. =0: strict schema filtering drops undeclared tools back to literal content while keeping declared ones.
        let mut p_strict = StreamOutputParser::new(ParserKind::Qwen4, declared.clone())
            .with_forward_unknown_tools(false)
            .with_toolcall_compat_mode(true);
        let (c_strict, _, calls_strict) =
            collect_stream(&mut p_strict, &[unknown_xml, known_json]);
        assert!(c_strict.contains("<function=mystery_tool>"));
        assert_eq!(calls_strict.len(), 1);
        assert_eq!(calls_strict[0].name.as_deref(), Some("get_weather"));

        // 3. compat_mode=false disables legacy JSON fallback on Qwen4/Qwen3Coder.
        let mut p_nocompat = StreamOutputParser::new(ParserKind::Qwen3Coder, declared.clone())
            .with_forward_unknown_tools(true)
            .with_toolcall_compat_mode(false);
        let (c_nc, _, calls_nc) = collect_stream(&mut p_nocompat, &[known_json]);
        assert!(calls_nc.is_empty());
        assert!(c_nc.contains("\"get_weather\""));

        // 4. Muse-Glimmer ATEM respects forward_unknown_tools=true vs false.
        let muse_unknown = "<|start|>assistant to=mystery_tool<|message|><atem:function_calls><atem:invoke name=\"mystery_tool\"><atem:parameter name=\"k\">v</atem:parameter></atem:invoke></atem:function_calls><|eot|>";
        let mut pm_fwd = StreamOutputParser::new(ParserKind::MuseGlimmer, declared.clone())
            .with_forward_unknown_tools(true);
        let (_, _, mc_fwd) = collect_stream(&mut pm_fwd, &[muse_unknown]);
        assert_eq!(mc_fwd.len(), 1);
        assert_eq!(mc_fwd[0].name.as_deref(), Some("mystery_tool"));

        let mut pm_strict = StreamOutputParser::new(ParserKind::MuseGlimmer, declared)
            .with_forward_unknown_tools(false);
        let (mc_txt, _, mc_strict) = collect_stream(&mut pm_strict, &[muse_unknown]);
        assert!(mc_strict.is_empty());
        assert!(mc_txt.contains("<atem:invoke name=\"mystery_tool\">"));
    }
}
