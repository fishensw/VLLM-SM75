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

#[derive(Debug, Clone, PartialEq, Eq)]
struct MarkdownCodeState {
    at_line_start: bool,
    leading_spaces: usize,
    fence: Option<(u8, usize)>,
    pending_bt_fence_info: Option<usize>,
    inline_backticks: Option<usize>,
    prev_was_newline: bool,
}

impl Default for MarkdownCodeState {
    fn default() -> Self {
        Self {
            at_line_start: true,
            leading_spaces: 0,
            fence: None,
            pending_bt_fence_info: None,
            inline_backticks: None,
            prev_was_newline: false,
        }
    }
}

impl MarkdownCodeState {
    fn reset(&mut self) {
        *self = Self::default();
    }

    #[inline]
    fn in_code(&self) -> bool {
        self.fence.is_some()
            || self.pending_bt_fence_info.is_some()
            || self.inline_backticks.is_some()
    }

    /// Compute the safe byte prefix of `s` that can be scanned without splitting a trailing
    /// backtick/tilde run or a potential closing code-fence line at EOF of the current chunk.
    fn safe_scan_limit(&self, s: &str) -> usize {
        let bytes = s.as_bytes();
        let len = bytes.len();
        if len == 0 {
            return 0;
        }
        // 1. Hold back trailing potential closing-fence line when inside a fence or when
        //    the current pending buffer itself opens a fence. Check the last line.
        let last_line_start = bytes
            .iter()
            .rposition(|&b| b == b'\n')
            .map_or(0, |p| p + 1);
        let last_line = &bytes[last_line_start..];
        if !last_line.is_empty() {
            let mut k = 0;
            while k < last_line.len() && k < 3 && last_line[k] == b' ' {
                k += 1;
            }
            if k < last_line.len() && (last_line[k] == b'`' || last_line[k] == b'~') {
                let fc = last_line[k];
                let mut m = k;
                while m < last_line.len() && last_line[m] == fc {
                    m += 1;
                }
                let rest = &last_line[m..];
                if rest.iter().all(|&b| b == b' ' || b == b'\t' || b == b'\r') {
                    // Could be opening/closing fence split across chunks; hold back from line start
                    // (capped so pathological lines of spaces+backticks cannot buffer unboundedly).
                    if last_line.len() <= 64 {
                        return last_line_start;
                    }
                }
            }
        }
        // 2. Hold back any short trailing run of backticks so multi-backtick runs (` `` `, ```` ``` ````)
        //    are always counted at their maximal length across arbitrary chunk splits.
        if bytes[len - 1] == b'`' {
            let mut run_start = len - 1;
            while run_start > 0 && bytes[run_start - 1] == b'`' {
                run_start -= 1;
            }
            if len - run_start <= 16 {
                // Include a preceding unpaired `\` in normal text so `\`` is never split
                // across chunks in token-ID mode.
                if !self.in_code() && run_start > 0 && bytes[run_start - 1] == b'\\' {
                    let mut bs_start = run_start - 1;
                    while bs_start > 0 && bytes[bs_start - 1] == b'\\' {
                        bs_start -= 1;
                    }
                    if (run_start - bs_start) % 2 == 1 {
                        return run_start - 1;
                    }
                }
                return run_start;
            }
        }
        // 3. Hold back a trailing unpaired `\` in normal prose so backslash-escaped delimiters
        //    (`\` + `` ` `` / `~` / `\`) split across chunks are scanned atomically.
        if !self.in_code() && bytes[len - 1] == b'\\' {
            let mut bs_start = len - 1;
            while bs_start > 0 && bytes[bs_start - 1] == b'\\' {
                bs_start -= 1;
            }
            if (len - bs_start) % 2 == 1 {
                return len - 1;
            }
        }
        len
    }

    /// Advance state across one logical unit starting at `s[pos..]`, returning the new byte offset.
    /// `is_final` indicates no more bytes will follow `s` (used when flushing before EOF or special token).
    fn advance_step(&mut self, s: &str, pos: usize, is_final: bool) -> usize {
        let bytes = s.as_bytes();
        let len = bytes.len();
        if pos >= len {
            return len;
        }
        let b = bytes[pos];

        if let Some((fc, flen)) = self.fence {
            if self.at_line_start {
                if b == b' ' && self.leading_spaces < 3 {
                    self.leading_spaces += 1;
                    return pos + 1;
                }
                if b == fc {
                    let mut end = pos;
                    while end < len && bytes[end] == fc {
                        end += 1;
                    }
                    let run_len = end - pos;
                    if run_len >= flen {
                        let mut tail = end;
                        while tail < len && (bytes[tail] == b' ' || bytes[tail] == b'\t' || bytes[tail] == b'\r') {
                            tail += 1;
                        }
                        if tail < len && bytes[tail] == b'\n' {
                            self.fence = None;
                            self.at_line_start = true;
                            self.leading_spaces = 0;
                            self.prev_was_newline = true;
                            return tail + 1;
                        }
                        if tail == len && is_final {
                            self.fence = None;
                            self.at_line_start = true;
                            self.leading_spaces = 0;
                            self.prev_was_newline = false;
                            return tail;
                        }
                    }
                    self.at_line_start = false;
                    return end;
                }
                if b == b'\n' {
                    self.at_line_start = true;
                    self.leading_spaces = 0;
                    return pos + 1;
                }
                if b == b'\r' {
                    return pos + 1;
                }
                self.at_line_start = false;
                let ch_len = s[pos..].chars().next().map_or(1, char::len_utf8);
                return pos + ch_len;
            }
            if b == b'\n' {
                self.at_line_start = true;
                self.leading_spaces = 0;
                return pos + 1;
            }
            let ch_len = s[pos..].chars().next().map_or(1, char::len_utf8);
            return pos + ch_len;
        }

        if let Some(open_len) = self.pending_bt_fence_info {
            if b == b'\n' {
                self.pending_bt_fence_info = None;
                self.fence = Some((b'`', open_len));
                self.at_line_start = true;
                self.leading_spaces = 0;
                self.prev_was_newline = true;
                return pos + 1;
            }
            if b == b'`' {
                let mut end = pos;
                while end < len && bytes[end] == b'`' {
                    end += 1;
                }
                let run_len = end - pos;
                self.pending_bt_fence_info = None;
                if run_len != open_len {
                    self.inline_backticks = Some(open_len);
                }
                self.at_line_start = false;
                self.prev_was_newline = false;
                return end;
            }
            self.at_line_start = false;
            self.prev_was_newline = false;
            let ch_len = s[pos..].chars().next().map_or(1, char::len_utf8);
            return pos + ch_len;
        }

        if let Some(open_len) = self.inline_backticks {
            if b == b'`' {
                let mut end = pos;
                while end < len && bytes[end] == b'`' {
                    end += 1;
                }
                let run_len = end - pos;
                if self.at_line_start && run_len >= 3 {
                    // CommonMark §4.5: fenced code block interrupts paragraph & unclosed inline span.
                    self.inline_backticks = None;
                    self.pending_bt_fence_info = Some(run_len);
                } else if run_len == open_len {
                    self.inline_backticks = None;
                }
                self.at_line_start = false;
                self.prev_was_newline = false;
                return end;
            }
            if self.at_line_start && b == b'~' {
                let mut end = pos;
                while end < len && bytes[end] == b'~' {
                    end += 1;
                }
                let run_len = end - pos;
                if run_len >= 3 {
                    // CommonMark §4.5: tilde fence interrupts paragraph & unclosed inline span.
                    self.inline_backticks = None;
                    self.fence = Some((b'~', run_len));
                }
                self.at_line_start = false;
                self.prev_was_newline = false;
                return end;
            }
            if b == b'\n' {
                if self.prev_was_newline {
                    self.inline_backticks = None;
                }
                self.at_line_start = true;
                self.leading_spaces = 0;
                self.prev_was_newline = true;
                return pos + 1;
            }
            if b == b'\r' {
                return pos + 1;
            }
            if b == b' ' && self.at_line_start && self.leading_spaces < 3 {
                self.leading_spaces += 1;
                return pos + 1;
            }
            self.at_line_start = false;
            if b != b' ' && b != b'\t' {
                self.prev_was_newline = false;
            }
            let ch_len = s[pos..].chars().next().map_or(1, char::len_utf8);
            return pos + ch_len;
        }

        // Normal (unprotected) text
        if b == b'\n' {
            self.at_line_start = true;
            self.leading_spaces = 0;
            self.prev_was_newline = true;
            return pos + 1;
        }
        if b == b'\r' {
            return pos + 1;
        }
        if self.at_line_start && b == b' ' && self.leading_spaces < 3 {
            self.leading_spaces += 1;
            return pos + 1;
        }
        if b == b'\\' && pos + 1 < len && matches!(bytes[pos + 1], b'`' | b'~' | b'\\') {
            self.at_line_start = false;
            self.prev_was_newline = false;
            return pos + 2;
        }
        if b == b'`' {
            let mut end = pos;
            while end < len && bytes[end] == b'`' {
                end += 1;
            }
            let run_len = end - pos;
            if self.at_line_start && run_len >= 3 {
                self.pending_bt_fence_info = Some(run_len);
            } else {
                self.inline_backticks = Some(run_len);
            }
            self.at_line_start = false;
            self.prev_was_newline = false;
            return end;
        }
        if self.at_line_start && b == b'~' {
            let mut end = pos;
            while end < len && bytes[end] == b'~' {
                end += 1;
            }
            let run_len = end - pos;
            if run_len >= 3 {
                self.fence = Some((b'~', run_len));
            }
            self.at_line_start = false;
            self.prev_was_newline = false;
            return end;
        }
        self.at_line_start = false;
        self.prev_was_newline = false;
        let ch_len = s[pos..].chars().next().map_or(1, char::len_utf8);
        pos + ch_len
    }

    fn advance_all(&mut self, s: &str, is_final: bool) {
        let mut pos = 0;
        while pos < s.len() {
            pos = self.advance_step(s, pos, is_final);
        }
    }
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
    thinking_parsing_enabled: bool,
    forward_unknown_tools: bool,
    toolcall_compat_mode: bool,
    think_start_id: Option<u32>,
    think_end_id: Option<u32>,
    tool_call_start_id: Option<u32>,
    tool_call_end_id: Option<u32>,
    used_token_mode: bool,
    state: ParserState,
    muse_state: MuseState,
    allow_leading_think_end_strip: bool,
    trim_leading_after_think: bool,
    md_code: MarkdownCodeState,
    pending: String,
    tool_buf: String,
    next_tool_index: usize,
    call_id_prefix: String,
    emitted_tool_calls: bool,
}

/// Typed tool-call parser options overriding `SM75_TOOLCALL_FORWARD_UNKNOWN` and
/// `SM75_TOOLCALL_COMPAT_MODE` without mutating process environment variables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallParserOptions {
    pub forward_unknown_tools: bool,
    pub toolcall_compat_mode: bool,
}

impl Default for ToolCallParserOptions {
    fn default() -> Self {
        Self {
            forward_unknown_tools: true,
            toolcall_compat_mode: true,
        }
    }
}

impl ToolCallParserOptions {
    pub const fn new(forward_unknown_tools: bool, toolcall_compat_mode: bool) -> Self {
        Self {
            forward_unknown_tools,
            toolcall_compat_mode,
        }
    }

    pub fn from_env() -> Self {
        Self {
            forward_unknown_tools: env_toolcall_forward_unknown(),
            toolcall_compat_mode: env_toolcall_compat_mode(),
        }
    }
}

impl StreamOutputParser {
    pub fn new(kind: ParserKind, tools: Vec<ToolDefinition>) -> Self {
        Self::new_with_options(kind, tools, ToolCallParserOptions::from_env())
    }

    /// Construct a parser with explicit typed tool-call compatibility options (bypassing env lookups).
    pub fn new_with_options(
        kind: ParserKind,
        tools: Vec<ToolDefinition>,
        options: ToolCallParserOptions,
    ) -> Self {
        Self {
            kind,
            tools,
            tool_parsing_enabled: true,
            thinking_parsing_enabled: true,
            forward_unknown_tools: options.forward_unknown_tools,
            toolcall_compat_mode: options.toolcall_compat_mode,
            think_start_id: None,
            think_end_id: None,
            tool_call_start_id: None,
            tool_call_end_id: None,
            used_token_mode: false,
            state: ParserState::Normal,
            muse_state: MuseState::Header,
            allow_leading_think_end_strip: true,
            trim_leading_after_think: false,
            md_code: MarkdownCodeState::default(),
            pending: String::new(),
            tool_buf: String::new(),
            next_tool_index: 0,
            call_id_prefix: "call_sm75".to_string(),
            emitted_tool_calls: false,
        }
    }

    /// Apply typed tool-call options in a single builder step.
    pub fn with_toolcall_options(mut self, options: ToolCallParserOptions) -> Self {
        self.forward_unknown_tools = options.forward_unknown_tools;
        self.toolcall_compat_mode = options.toolcall_compat_mode;
        self
    }

    /// Enable or disable `<tool_call>...</tool_call>` interception.
    /// When disabled, `<tool_call>` tags in normal output are emitted verbatim as content.
    pub fn with_tool_parsing(mut self, enabled: bool) -> Self {
        self.tool_parsing_enabled = enabled;
        self
    }

    /// Enable or disable `<think>...</think>` interception.
    /// When disabled, literal `<think>` tags in output are emitted verbatim as content.
    pub fn with_thinking_parsing(mut self, enabled: bool) -> Self {
        self.thinking_parsing_enabled = enabled;
        if !enabled {
            if self.state == ParserState::Thinking {
                self.state = ParserState::Normal;
            }
            self.allow_leading_think_end_strip = false;
        }
        self
    }

    /// Configure explicit special token IDs for token-ID-aware boundary detection from
    /// a tokenizer's `SpecialTokens` registry (only binds IDs whose `str_of` matches).
    pub fn with_special_tokens(mut self, sp: &crate::special::SpecialTokens) -> Self {
        if sp.is_muse_glimmer() {
            self.think_start_id = None;
            self.think_end_id = None;
            self.tool_call_start_id = None;
            self.tool_call_end_id = None;
            return self;
        }
        self.think_start_id =
            (sp.str_of(sp.think_start) == Some(TOK_THINK_START)).then_some(sp.think_start);
        self.think_end_id =
            (sp.str_of(sp.think_end) == Some(TOK_THINK_END)).then_some(sp.think_end);
        self.tool_call_start_id = (sp.str_of(sp.tool_call_start) == Some(TOK_TOOL_CALL_START))
            .then_some(sp.tool_call_start);
        self.tool_call_end_id =
            (sp.str_of(sp.tool_call_end) == Some(TOK_TOOL_CALL_END)).then_some(sp.tool_call_end);
        self
    }

    /// Explicitly configure special token IDs for `<think>`, `</think>`, `<tool_call>`, `</tool_call>`.
    pub fn with_special_token_ids(
        mut self,
        think_start_id: Option<u32>,
        think_end_id: Option<u32>,
        tool_call_start_id: Option<u32>,
        tool_call_end_id: Option<u32>,
    ) -> Self {
        self.think_start_id = think_start_id;
        self.think_end_id = think_end_id;
        self.tool_call_start_id = tool_call_start_id;
        self.tool_call_end_id = tool_call_end_id;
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
            self.thinking_parsing_enabled = true;
            self.state = ParserState::Thinking;
            self.muse_state = MuseState::Reasoning;
            self.allow_leading_think_end_strip = false;
            self.md_code.reset();
        } else {
            self.state = ParserState::Normal;
            self.muse_state = MuseState::Header;
            self.allow_leading_think_end_strip = self.thinking_parsing_enabled;
            self.md_code.reset();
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

    /// Feed an incremental UTF-8 text chunk (text-only fallback with full Markdown fence &
    /// inline-backtick protection).
    pub fn push_text(&mut self, text: &str) -> ParsedDelta {
        let mut out = ParsedDelta::default();
        if text.is_empty() {
            return out;
        }
        self.pending.push_str(text);
        self.drain(&mut out, false);
        out
    }

    /// Feed an incremental UTF-8 text chunk and receive immediately safe deltas.
    pub fn feed(&mut self, chunk: &str) -> ParsedDelta {
        self.push_text(chunk)
    }

    /// Token-ID-aware incremental entry point.
    ///
    /// When special token IDs (`think_start_id`, `think_end_id`, `tool_call_start_id`,
    /// `tool_call_end_id`) are configured, ONLY genuine special token IDs outside Markdown
    /// fenced code blocks and inline backtick spans transition into/out of thinking or
    /// tool-call states for those bound tags; ordinary BPE tokens decoding to `<think>` or
    /// `<tool_call>` stay literal content. Unbound tags fall back to text scanning with full
    /// Markdown code protection.
    pub fn push_token(&mut self, token_id: u32, text: &str) -> ParsedDelta {
        self.used_token_mode = true;
        let mut out = ParsedDelta::default();
        if self.kind == ParserKind::MuseGlimmer {
            if !text.is_empty() {
                self.pending.push_str(text);
                self.drain_muse(&mut out);
            }
            return out;
        }

        let matched_special: Option<&'static str> = if Some(token_id) == self.think_start_id {
            Some(TOK_THINK_START)
        } else if Some(token_id) == self.think_end_id {
            Some(TOK_THINK_END)
        } else if Some(token_id) == self.tool_call_start_id {
            Some(TOK_TOOL_CALL_START)
        } else if Some(token_id) == self.tool_call_end_id {
            Some(TOK_TOOL_CALL_END)
        } else {
            None
        };

        if let Some(sp_tag) = matched_special {
            // If IncrementalTokenDecoder flushed any preceding non-special bytes before `sp_tag`,
            // process those ordinary bytes first.
            if let Some(prefix) = text.strip_suffix(sp_tag) {
                if !prefix.is_empty() {
                    self.pending.push_str(prefix);
                    self.drain(&mut out, true);
                }
            } else if !text.is_empty() && text != sp_tag {
                self.pending.push_str(text);
                self.drain(&mut out, true);
            }
            // Commit any held-back ordinary bytes (e.g. a trailing `` ` `` from the previous token)
            // before inspecting `self.md_code.in_code()` for this special token.
            self.flush_pending_before_special_token(&mut out, sp_tag);
            self.handle_special_token(sp_tag, &mut out);
            return out;
        }

        if !text.is_empty() {
            self.pending.push_str(text);
            self.drain(&mut out, true);
        }
        out
    }

    fn flush_pending_before_special_token(&mut self, out: &mut ParsedDelta, incoming_tag: &str) {
        if self.pending.is_empty() {
            return;
        }
        // If we are about to see a leading orphan `</think>` after whitespace, let the special
        // token handler strip the leading whitespace cleanly.
        if incoming_tag == TOK_THINK_END
            && self.state == ParserState::Normal
            && self.allow_leading_think_end_strip
            && self
                .pending
                .bytes()
                .all(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
        {
            return;
        }
        let leftover = std::mem::take(&mut self.pending);
        match self.state {
            ParserState::Normal => {
                let mut slice = leftover.as_str();
                if self.trim_leading_after_think {
                    slice = slice.trim_start_matches(|c| c == '\r' || c == '\n');
                    if !slice.is_empty() {
                        self.trim_leading_after_think = false;
                    }
                }
                if !slice.is_empty() {
                    self.md_code.advance_all(slice, true);
                    self.allow_leading_think_end_strip = false;
                    out.push_content(slice);
                }
            }
            ParserState::Thinking => {
                self.md_code.advance_all(&leftover, true);
                out.push_reasoning(&leftover);
            }
            ParserState::InToolCall => {
                self.tool_buf.push_str(&leftover);
            }
        }
    }

    fn handle_special_token(&mut self, sp_tag: &'static str, out: &mut ParsedDelta) {
        match sp_tag {
            TOK_THINK_START => {
                if self.state == ParserState::Normal
                    && self.thinking_parsing_enabled
                    && !self.md_code.in_code()
                {
                    self.state = ParserState::Thinking;
                    self.allow_leading_think_end_strip = false;
                    self.trim_leading_after_think = false;
                    self.md_code.reset();
                } else {
                    self.emit_literal_in_current_state(sp_tag, out);
                }
            }
            TOK_THINK_END => {
                if self.state == ParserState::Thinking {
                    self.state = ParserState::Normal;
                    self.allow_leading_think_end_strip = false;
                    self.trim_leading_after_think = true;
                    self.md_code.reset();
                } else if self.state == ParserState::Normal
                    && self.allow_leading_think_end_strip
                    && self
                        .pending
                        .bytes()
                        .all(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
                {
                    self.pending.clear();
                    self.allow_leading_think_end_strip = false;
                    self.trim_leading_after_think = true;
                } else {
                    self.emit_literal_in_current_state(sp_tag, out);
                }
            }
            TOK_TOOL_CALL_START => {
                if self.state == ParserState::Normal
                    && self.tool_parsing_enabled
                    && !self.md_code.in_code()
                {
                    self.tool_buf.clear();
                    self.state = ParserState::InToolCall;
                    self.allow_leading_think_end_strip = false;
                    self.trim_leading_after_think = false;
                } else {
                    self.emit_literal_in_current_state(sp_tag, out);
                }
            }
            TOK_TOOL_CALL_END => {
                if self.state == ParserState::InToolCall {
                    let body = std::mem::take(&mut self.tool_buf);
                    if let Some(tc) = self.parse_tool_call_body(&body) {
                        self.emitted_tool_calls = true;
                        out.tool_calls.push(tc);
                    } else {
                        out.push_content(TOK_TOOL_CALL_START);
                        out.push_content(&body);
                        out.push_content(TOK_TOOL_CALL_END);
                    }
                    self.state = ParserState::Normal;
                    self.allow_leading_think_end_strip = false;
                } else {
                    self.emit_literal_in_current_state(sp_tag, out);
                }
            }
            _ => self.emit_literal_in_current_state(sp_tag, out),
        }
    }

    fn emit_literal_in_current_state(&mut self, text: &str, out: &mut ParsedDelta) {
        if text.is_empty() {
            return;
        }
        match self.state {
            ParserState::Normal => {
                self.allow_leading_think_end_strip = false;
                self.trim_leading_after_think = false;
                self.md_code.advance_all(text, false);
                out.push_content(text);
            }
            ParserState::Thinking => {
                self.md_code.advance_all(text, false);
                out.push_reasoning(text);
            }
            ParserState::InToolCall => {
                self.tool_buf.push_str(text);
            }
        }
    }

    /// Flush all buffered state at end-of-stream.
    pub fn finish(&mut self) -> ParsedDelta {
        let mut out = ParsedDelta::default();
        self.drain(&mut out, self.used_token_mode);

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
                    self.flush_muse_tool_body(&recipient, &body, &mut out);
                }
            }
            return out;
        }
        match self.state {
            ParserState::Normal => {
                if !leftover.is_empty() {
                    self.md_code.advance_all(&leftover, true);
                    out.push_content(&leftover);
                }
            }
            ParserState::Thinking => {
                if !leftover.is_empty() {
                    self.md_code.advance_all(&leftover, true);
                    out.push_reasoning(&leftover);
                }
            }
            ParserState::InToolCall => {
                self.tool_buf.push_str(&leftover);
                let body = std::mem::take(&mut self.tool_buf);
                if let Some(tc) = self.parse_tool_call_body(&body) {
                    self.emitted_tool_calls = true;
                    out.tool_calls.push(tc);
                } else {
                    out.push_content(TOK_TOOL_CALL_START);
                    out.push_content(&body);
                }
            }
        }
        self.state = ParserState::Normal;
        self.allow_leading_think_end_strip = false;
        self.trim_leading_after_think = false;
        self.md_code.reset();
        out
    }

    fn drain(&mut self, out: &mut ParsedDelta, token_mode: bool) {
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
                    if self.allow_leading_think_end_strip
                        && !(token_mode && self.think_end_id.is_some())
                    {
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
                    } else if self.allow_leading_think_end_strip {
                        // In token-ID mode with bound `think_end_id`, wait while only leading
                        // whitespace has arrived; once any non-whitespace ordinary text arrives,
                        // disable leading strip.
                        let all_ws = self
                            .pending
                            .bytes()
                            .all(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'));
                        if all_ws {
                            break;
                        }
                        self.allow_leading_think_end_strip = false;
                    }

                    let mut tags_buf: [&str; 2] = ["", ""];
                    let mut tag_cnt = 0usize;
                    if self.thinking_parsing_enabled
                        && !(token_mode && self.think_start_id.is_some())
                    {
                        tags_buf[tag_cnt] = TOK_THINK_START;
                        tag_cnt += 1;
                    }
                    if self.tool_parsing_enabled
                        && !(token_mode && self.tool_call_start_id.is_some())
                    {
                        tags_buf[tag_cnt] = TOK_TOOL_CALL_START;
                        tag_cnt += 1;
                    }
                    let tags = &tags_buf[..tag_cnt];
                    let safe_limit = self.md_code.safe_scan_limit(&self.pending);

                    if tags.is_empty() {
                        if safe_limit > 0 {
                            let emit = &self.pending[..safe_limit];
                            self.md_code.advance_all(emit, false);
                            out.push_content(emit);
                            self.pending.drain(..safe_limit);
                        }
                        break;
                    }

                    match scan_unprotected_tags(&self.pending, safe_limit, &self.md_code, tags) {
                        TagScanResult::Found {
                            pos,
                            tag,
                            state_at_pos,
                        } => {
                            if pos > 0 {
                                out.push_content(&self.pending[..pos]);
                            }
                            self.pending.drain(..pos + tag.len());
                            self.allow_leading_think_end_strip = false;
                            if tag == TOK_THINK_START {
                                self.state = ParserState::Thinking;
                                self.md_code.reset();
                            } else {
                                self.tool_buf.clear();
                                self.state = ParserState::InToolCall;
                                self.md_code = state_at_pos;
                            }
                            continue;
                        }
                        TagScanResult::HoldPrefix {
                            emit_len,
                            state_at_emit,
                        } => {
                            if emit_len > 0 {
                                out.push_content(&self.pending[..emit_len]);
                                self.pending.drain(..emit_len);
                                self.md_code = state_at_emit;
                            }
                            break;
                        }
                    }
                }
                ParserState::Thinking => {
                    let safe_limit = self.md_code.safe_scan_limit(&self.pending);
                    if token_mode && self.think_end_id.is_some() {
                        if safe_limit > 0 {
                            let emit = &self.pending[..safe_limit];
                            self.md_code.advance_all(emit, false);
                            out.push_reasoning(emit);
                            self.pending.drain(..safe_limit);
                        }
                        break;
                    }
                    let tags = [TOK_THINK_END];
                    match scan_unprotected_tags(&self.pending, safe_limit, &self.md_code, &tags) {
                        TagScanResult::Found { pos, tag, .. } => {
                            if pos > 0 {
                                out.push_reasoning(&self.pending[..pos]);
                            }
                            self.pending.drain(..pos + tag.len());
                            self.state = ParserState::Normal;
                            self.allow_leading_think_end_strip = false;
                            self.trim_leading_after_think = true;
                            self.md_code.reset();
                            continue;
                        }
                        TagScanResult::HoldPrefix {
                            emit_len,
                            state_at_emit,
                        } => {
                            if emit_len > 0 {
                                out.push_reasoning(&self.pending[..emit_len]);
                                self.pending.drain(..emit_len);
                                self.md_code = state_at_emit;
                            }
                            break;
                        }
                    }
                }
                ParserState::InToolCall => {
                    if token_mode && self.tool_call_end_id.is_some() {
                        let chunk = std::mem::take(&mut self.pending);
                        self.tool_buf.push_str(&chunk);
                        break;
                    }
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
                    if is_valid_muse_header_prefix(prefix) {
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
        let mut parsed = parse_atem_calls(
            recipient,
            raw_body,
            &self.tools,
            self.forward_unknown_tools,
        );
        if parsed.is_empty() && raw_body.trim().is_empty() {
            let trimmed_recip = recipient.trim();
            if !trimmed_recip.is_empty() && trimmed_recip != "tool" {
                let mut resolved_name = trimmed_recip.to_string();
                let mut schema_opt = find_muse_tool_schema(&self.tools, &resolved_name);
                if schema_opt.is_none() {
                    let bytes = resolved_name.as_bytes();
                    if bytes.len() % 2 == 1 {
                        let mid = bytes.len() / 2;
                        if bytes[mid] == b'.' && resolved_name[..mid] == resolved_name[mid + 1..] {
                            let folded = resolved_name[..mid].to_string();
                            if let Some(folded_schema) = find_muse_tool_schema(&self.tools, &folded)
                            {
                                resolved_name = folded;
                                schema_opt = Some(folded_schema);
                            }
                        }
                    }
                }
                let allowed = !has_declared_muse_tools(&self.tools)
                    || self.forward_unknown_tools
                    || schema_opt.is_some();
                if allowed {
                    parsed.push((resolved_name, Value::Object(Map::new())));
                }
            }
        }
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
        let body = match after_header.rfind(FN_END) {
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
            let (raw_val, next_cursor) =
                match find_xml_param_end_boundary(after_key, PARAM_PREFIX, PARAM_END, schema_props)
                {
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

enum TagScanResult<'a> {
    Found {
        pos: usize,
        tag: &'a str,
        state_at_pos: MarkdownCodeState,
    },
    HoldPrefix {
        emit_len: usize,
        state_at_emit: MarkdownCodeState,
    },
}

fn scan_unprotected_tags<'a>(
    pending: &str,
    safe_limit: usize,
    initial_code: &MarkdownCodeState,
    tags: &[&'a str],
) -> TagScanResult<'a> {
    let mut probe = initial_code.clone();
    let max_prefix = tags
        .iter()
        .map(|t| t.len().saturating_sub(1))
        .max()
        .unwrap_or(0);
    let len = pending.len();
    let prefix_window_start = len.saturating_sub(max_prefix);

    let mut pos = 0usize;
    while pos < safe_limit {
        if !probe.in_code() && pending.as_bytes()[pos] == b'<' {
            let rem = &pending[pos..];
            for &tag in tags {
                if rem.starts_with(tag) {
                    return TagScanResult::Found {
                        pos,
                        tag,
                        state_at_pos: probe,
                    };
                }
            }
            if pos >= prefix_window_start
                && tags
                    .iter()
                    .any(|t| is_strict_proper_prefix(rem.as_bytes(), t.as_bytes()))
            {
                return TagScanResult::HoldPrefix {
                    emit_len: pos,
                    state_at_emit: probe,
                };
            }
        }
        let next = probe.advance_step(pending, pos, false);
        if next > safe_limit {
            break;
        }
        pos = next;
    }
    TagScanResult::HoldPrefix {
        emit_len: pos,
        state_at_emit: probe,
    }
}

const MAX_MUSE_HEADER_PREFIX_BYTES: usize = 128;
const MAX_MUSE_RECIPIENT_BYTES: usize = 96;

fn is_valid_muse_recipient_prefix(s: &str) -> bool {
    if s.len() > MAX_MUSE_RECIPIENT_BYTES {
        return false;
    }
    let (recip, tail) = match s.find('<') {
        Some(i) => (&s[..i], &s[i..]),
        None => (s, ""),
    };
    if !recip
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'/'))
    {
        return false;
    }
    tail.is_empty() || TOK_MUSE_MESSAGE.starts_with(tail)
}

fn is_valid_muse_header_prefix(prefix: &str) -> bool {
    if prefix.len() > MAX_MUSE_HEADER_PREFIX_BYTES || prefix.contains(['\r', '\n']) {
        return false;
    }
    if MUSE_ASSISTANT_START.starts_with(prefix)
        || TOK_MUSE_MESSAGE.starts_with(prefix)
        || "to=".starts_with(prefix)
        || MUSE_END_TAGS.iter().any(|t| t.starts_with(prefix))
    {
        return true;
    }
    if let Some(after_start) = prefix.strip_prefix(MUSE_ASSISTANT_START) {
        let rest = after_start.trim_start_matches(' ');
        if rest.is_empty() || "to=".starts_with(rest) || TOK_MUSE_MESSAGE.starts_with(rest) {
            return true;
        }
        if let Some(after_to) = rest.strip_prefix("to=") {
            return is_valid_muse_recipient_prefix(after_to);
        }
        return false;
    }
    if let Some(after_to) = prefix.strip_prefix("to=") {
        return is_valid_muse_recipient_prefix(after_to);
    }
    false
}

fn parse_valid_xml_param_name<'a>(s: &'a str, param_prefix: &str) -> Option<&'a str> {
    let rest = s.strip_prefix(param_prefix)?;
    let end = rest.find('>')?;
    let name = rest[..end].trim();
    if name.is_empty() || name.len() > 128 {
        return None;
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return None;
    }
    Some(name)
}

/// Boundary-aware scan for the real closing `</parameter>` delimiter so parameter bodies
/// containing literal `</parameter>` strings (e.g. code/docs) are not truncated prematurely.
fn find_xml_param_end_boundary(
    after_key: &str,
    param_prefix: &str,
    param_end: &str,
    schema_props: Option<&Map<String, Value>>,
) -> Option<usize> {
    let mut first_valid_any: Option<usize> = None;
    let mut last_eof_valid: Option<usize> = None;
    let mut unknown_fallback: Option<usize> = None;
    let mut search_from = 0usize;

    while let Some(rel) = after_key[search_from..].find(param_end) {
        let pos = search_from + rel;
        let after_end = &after_key[pos + param_end.len()..];
        let trimmed_after = after_end.trim_start();
        if trimmed_after.is_empty() {
            last_eof_valid = Some(pos);
        } else if after_end.starts_with('\n')
            || after_end.starts_with("\r\n")
            || after_end.starts_with('<')
        {
            if let Some(next_name) = parse_valid_xml_param_name(trimmed_after, param_prefix) {
                if let Some(props) = schema_props.filter(|p| !p.is_empty()) {
                    if props.contains_key(next_name) {
                        return Some(pos);
                    } else if unknown_fallback.is_none() {
                        unknown_fallback = Some(pos);
                    }
                } else if first_valid_any.is_none() {
                    first_valid_any = Some(pos);
                }
            }
        }
        search_from = pos + param_end.len();
    }

    first_valid_any
        .or(last_eof_valid)
        .or(unknown_fallback)
        .or_else(|| after_key.rfind(param_end))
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

    #[test]
    fn layer_a_thinking_toggle_markdown_protection_token_id_and_xml_boundaries() {
        use crate::special::SpecialTokens;

        // 1. with_thinking_parsing(false) preserves literal <think> tags as content.
        let mut p_off = StreamOutputParser::new(ParserKind::Qwen4, Vec::new())
            .with_thinking_parsing(false)
            .with_tool_parsing(false);
        let (c_off, r_off, _) = collect_stream(&mut p_off, &["Literal <think>abc</think> end."]);
        assert_eq!(c_off, "Literal <think>abc</think> end.");
        assert!(r_off.is_empty());

        // 2. Inline backticks and fenced code blocks protect <think>, </think>, <tool_call> even 1-char-at-a-time.
        let sample = concat!(
            "Explain `<think>` and ``<tool_call>`` in prose.\n",
            "```xml\n<tool_call>\n<function=fake></function>\n</tool_call>\n```\n",
            "~~~txt\n<think>not reasoning</think>\n~~~\n",
            "<think>Checking `</think>` inside reasoning.</think>\n",
            "Final answer."
        );
        let mut p_md = StreamOutputParser::new(ParserKind::Qwen4, Vec::new());
        let chars: Vec<String> = sample.chars().map(|c| c.to_string()).collect();
        let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
        let (c_md, r_md, t_md) = collect_stream(&mut p_md, &refs);
        assert!(t_md.is_empty(), "fenced/backticked tool_call must not trigger");
        assert_eq!(r_md, "Checking `</think>` inside reasoning.");
        assert!(c_md.contains("Explain `<think>` and ``<tool_call>`` in prose."));
        assert!(c_md.contains("<function=fake></function>"));
        assert!(c_md.contains("<think>not reasoning</think>"));
        assert!(c_md.ends_with("Final answer."));

        // 3. Token-ID-aware push_token: ordinary BPE tokens decoding to <think> never hijack.
        let sp = SpecialTokens::qwen4_default();
        let mut p_tok = StreamOutputParser::new(ParserKind::Qwen4, Vec::new())
            .with_special_tokens(&sp);
        let d_ord = p_tok.push_token(42, "<think>ordinary</think>");
        assert_eq!(d_ord.content.as_deref(), Some("<think>ordinary</think>"));
        assert!(d_ord.reasoning_content.is_none());
        // Genuine special tokens transition cleanly.
        assert!(p_tok.push_token(sp.think_start, TOK_THINK_START).is_empty());
        let d_r = p_tok.push_token(43, "real thought");
        assert_eq!(d_r.reasoning_content.as_deref(), Some("real thought"));
        assert!(p_tok.push_token(sp.think_end, TOK_THINK_END).is_empty());
        let d_c = p_tok.push_token(44, "\nhello");
        assert_eq!(d_c.content.as_deref(), Some("hello"));
        assert!(p_tok.finish().is_empty());

        // 4. parse_xml_tool_call preserves literal </function> and </parameter> inside arguments.
        let tools = vec![ToolDefinition::function(
            "write_file",
            "Write file",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "path": {"type": "string"}
                }
            }),
        )];
        let xml_nested = concat!(
            "<tool_call>\n<function=write_file>\n",
            "<parameter=code>\nconst A = \"</parameter>\";\nconst B = \"</function>\";\n</parameter>\n",
            "<parameter=path>\nparser.rs\n</parameter>\n",
            "</function>\n</tool_call>"
        );
        let mut p_xml = StreamOutputParser::new(ParserKind::Qwen4, tools);
        let (c_xml, _, calls_xml) = collect_stream(&mut p_xml, &[xml_nested]);
        assert!(c_xml.is_empty());
        assert_eq!(calls_xml.len(), 1);
        let args_xml: Value = serde_json::from_str(&calls_xml[0].arguments).unwrap();
        assert_eq!(
            args_xml["code"],
            "const A = \"</parameter>\";\nconst B = \"</function>\";"
        );
        assert_eq!(args_xml["path"], "parser.rs");

        // 5. finish() does not drop empty-body / zero-arg tool calls.
        let zero_tools = vec![ToolDefinition::function(
            "get_time",
            "Current time",
            serde_json::json!({"type": "object", "properties": {}}),
        )];
        let mut p_muse_zero = StreamOutputParser::new(ParserKind::MuseGlimmer, zero_tools);
        let (_, _, zero_calls) =
            collect_stream(&mut p_muse_zero, &["<|start|>assistant to=get_time<|message|>"]);
        assert_eq!(zero_calls.len(), 1);
        assert_eq!(zero_calls[0].name.as_deref(), Some("get_time"));
        assert_eq!(zero_calls[0].arguments, "{}");

        // 6. Narrow Muse Header "to=" lookahead flushes ordinary prose immediately without stalling.
        let mut p_muse_stall = StreamOutputParser::new(ParserKind::MuseGlimmer, Vec::new());
        let d_stall = p_muse_stall.feed("to=alice@example.com please check");
        assert_eq!(
            d_stall.content.as_deref(),
            Some("to=alice@example.com please check")
        );
    }

    #[test]
    fn genuine_think_end_closes_thinking_inside_unclosed_code_and_emits_content_and_tool_call() {
        use crate::special::SpecialTokens;

        let sp = SpecialTokens::qwen4_default();
        let tools = vec![ToolDefinition::function(
            "get_weather",
            "Weather",
            serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}}
            }),
        )];

        // Case 1: unclosed triple-backtick code fence inside <think> closed by genuine think_end_id.
        let mut p_fence = StreamOutputParser::new(ParserKind::Qwen4, tools.clone())
            .with_special_tokens(&sp);
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut calls = Vec::new();
        let mut acc = |d: ParsedDelta| {
            if let Some(c) = d.content {
                content.push_str(&c);
            }
            if let Some(r) = d.reasoning_content {
                reasoning.push_str(&r);
            }
            calls.extend(d.tool_calls);
        };
        acc(p_fence.push_token(sp.think_start, TOK_THINK_START));
        acc(p_fence.push_token(101, "Drafting snippet:\n```rust\nfn main() {"));
        acc(p_fence.push_token(sp.think_end, TOK_THINK_END));
        acc(p_fence.push_token(102, "\nChecking weather now."));
        acc(p_fence.push_token(sp.tool_call_start, TOK_TOOL_CALL_START));
        acc(p_fence.push_token(
            103,
            "\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n",
        ));
        acc(p_fence.push_token(sp.tool_call_end, TOK_TOOL_CALL_END));
        acc(p_fence.finish());

        assert_eq!(reasoning, "Drafting snippet:\n```rust\nfn main() {");
        assert_eq!(content, "Checking weather now.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].arguments).unwrap()["city"],
            "Tokyo"
        );

        // Case 2: unclosed inline backtick inside <think> closed by genuine think_end_id.
        let mut p_inline = StreamOutputParser::new(ParserKind::Qwen4, tools)
            .with_special_tokens(&sp);
        content.clear();
        reasoning.clear();
        calls.clear();
        let mut acc2 = |d: ParsedDelta| {
            if let Some(c) = d.content {
                content.push_str(&c);
            }
            if let Some(r) = d.reasoning_content {
                reasoning.push_str(&r);
            }
            calls.extend(d.tool_calls);
        };
        acc2(p_inline.push_token(sp.think_start, TOK_THINK_START));
        acc2(p_inline.push_token(201, "Unclosed `backtick inside thought"));
        acc2(p_inline.push_token(sp.think_end, TOK_THINK_END));
        acc2(p_inline.push_token(202, "\nAnswer text."));
        acc2(p_inline.push_token(sp.tool_call_start, TOK_TOOL_CALL_START));
        acc2(p_inline.push_token(
            203,
            "\n<function=get_weather>\n<parameter=city>\nOsaka\n</parameter>\n</function>\n",
        ));
        acc2(p_inline.push_token(sp.tool_call_end, TOK_TOOL_CALL_END));
        acc2(p_inline.finish());

        assert_eq!(reasoning, "Unclosed `backtick inside thought");
        assert_eq!(content, "Answer text.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].arguments).unwrap()["city"],
            "Osaka"
        );
    }

    #[test]
    fn markdown_escaped_delimiters_paragraph_interrupting_fences_and_xml_undeclared_param() {
        let tools = vec![ToolDefinition::function(
            "write_file",
            "Write file",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "path": {"type": "string"}
                }
            }),
        )];

        // 1. Escaped backtick `\` + `` ` `` in prose does not open inline code (1-char streaming).
        let escaped_sample = concat!(
            "Literal \\` tick before ",
            "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n",
            "<parameter=code>\nhi\n</parameter>\n</function>\n</tool_call>"
        );
        let chars: Vec<String> = escaped_sample.chars().map(|c| c.to_string()).collect();
        let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
        let mut p_esc = StreamOutputParser::new(ParserKind::Qwen4, tools.clone());
        let (c_esc, _, calls_esc) = collect_stream(&mut p_esc, &refs);
        assert_eq!(c_esc, "Literal \\` tick before ");
        assert_eq!(calls_esc.len(), 1);
        assert_eq!(calls_esc[0].name.as_deref(), Some("write_file"));

        // 2. Unclosed inline backtick interrupted on next line by fenced code block (``` and ~~~).
        let fence_interrupt_sample = concat!(
            "Unclosed `span here\n",
            "```py\n<tool_call>ignored</tool_call>\n```\n",
            "Another unclosed `span\n",
            "~~~txt\n<think>ignored</think>\n~~~\n",
            "<tool_call>\n<function=write_file>\n<parameter=path>\nb.py\n</parameter>\n",
            "<parameter=code>\nprint(1)\n</parameter>\n</function>\n</tool_call>"
        );
        let chars2: Vec<String> = fence_interrupt_sample.chars().map(|c| c.to_string()).collect();
        let refs2: Vec<&str> = chars2.iter().map(String::as_str).collect();
        let mut p_fi = StreamOutputParser::new(ParserKind::Qwen4, tools.clone());
        let (c_fi, r_fi, calls_fi) = collect_stream(&mut p_fi, &refs2);
        assert!(r_fi.is_empty());
        assert!(c_fi.contains("<tool_call>ignored</tool_call>"));
        assert!(c_fi.contains("<think>ignored</think>"));
        assert_eq!(calls_fi.len(), 1);
        let args_fi: Value = serde_json::from_str(&calls_fi[0].arguments).unwrap();
        assert_eq!(args_fi["path"], "b.py");
        assert_eq!(args_fi["code"], "print(1)");

        // 3. Embedded undeclared <parameter=foo> inside schema-declared parameter does not truncate.
        let xml_undeclared = concat!(
            "<tool_call>\n<function=write_file>\n",
            "<parameter=path>\ndoc.xml\n</parameter>\n",
            "<parameter=code>\n<parameter=foo>1</parameter>\n<parameter=bar>2</parameter>\n</parameter>\n",
            "</function>\n</tool_call>"
        );
        let mut p_xml = StreamOutputParser::new(ParserKind::Qwen4, tools);
        let (c_xml, _, calls_xml) = collect_stream(&mut p_xml, &[xml_undeclared]);
        assert!(c_xml.is_empty());
        assert_eq!(calls_xml.len(), 1);
        let args_xml: Value = serde_json::from_str(&calls_xml[0].arguments).unwrap();
        assert_eq!(args_xml["path"], "doc.xml");
        assert_eq!(
            args_xml["code"],
            "<parameter=foo>1</parameter>\n<parameter=bar>2</parameter>"
        );
    }
}
