use crate::chat::ToolDefinition;
use crate::special::{TOK_THINK_END, TOK_THINK_START, TOK_TOOL_CALL_END, TOK_TOOL_CALL_START};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};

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

/// Zero-regex streaming state-machine parser for `<think>...</think>` and
/// `<tool_call>...</tool_call>` (both Qwen4 JSON and Qwen3-Coder XML formats).
///
/// Handles arbitrary UTF-8 boundaries and multi-chunk split tags (e.g. `<thi` + `nk>`
/// or `<tool_` + `call>`) with O(n) single-pass scanning and zero regex dependencies.
#[derive(Debug, Clone)]
pub struct StreamOutputParser {
    kind: ParserKind,
    tools: Vec<ToolDefinition>,
    tool_parsing_enabled: bool,
    state: ParserState,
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
            state: ParserState::Normal,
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

    /// Start parser already inside `<think>` (when prompt prefilled `<think>\n`).
    pub fn with_initial_thinking(mut self, in_thinking: bool) -> Self {
        if in_thinking {
            self.state = ParserState::Thinking;
            self.allow_leading_think_end_strip = false;
        } else {
            self.state = ParserState::Normal;
            self.allow_leading_think_end_strip = true;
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

    fn parse_tool_call_body(&mut self, raw_body: &str) -> Option<ToolCallDelta> {
        let trimmed = raw_body.trim();
        if trimmed.is_empty() {
            return None;
        }

        let parsed = match self.kind {
            ParserKind::Qwen3Coder => self
                .parse_xml_tool_call(trimmed)
                .or_else(|| self.parse_json_tool_call(trimmed)),
            ParserKind::Qwen4 => self
                .parse_xml_tool_call(trimmed)
                .or_else(|| self.parse_json_tool_call(trimmed)),
        }?;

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
            .or_else(|| obj.get("parameters"))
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
}
