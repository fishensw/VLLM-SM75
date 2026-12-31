//! `llguidance`-backed structured output and tool-call grammar constraints.
//!
//! Bridges `sm75-tokenizer` vocabularies into `llguidance::toktrie::TokEnv`, compiles
//! OpenAI `response_format` (`json_object` / `json_schema`) and OpenAI/Anthropic tool
//! choice constraints into `llguidance::Constraint`, emits compact `sm75_core::GrammarMaskHook`
//! bitmasks (`Arc<[u32]>`), bypasses `<think>...</think>` reasoning segments freely, and
//! fuses `SingleToolStopMask` for `parallel_tool_calls == Some(false)`.

pub mod single_tool_mask;
pub mod tool_grammar;

pub use single_tool_mask::{build_allow_list_bitmask, SingleToolStopMask};
pub use tool_grammar::{
    build_forbid_tool_calls_lark, build_tool_call_lark, build_tool_call_schema,
    build_xml_tool_call_lark, compile_tool_grammar, compile_tool_grammar_for_parser,
    normalize_json_schema, ToolChoiceSpec, ToolGrammarPlan,
};

use crate::grammar::single_tool_mask::TagWindow;
use crate::protocol::ResponseFormat;
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};
use llguidance::{Constraint, ParserFactory};
use serde_json::{json, Value};
use sm75_core::{GrammarMaskHook, Result, Sm75Error};
use sm75_tokenizer::{
    ParserKind, Sm75Tokenizer, TokenizerFormat, ToolDefinition, TOK_THINK_END, TOK_THINK_START,
    TOK_TOOL_CALL_END, TOK_TOOL_CALL_START,
};
use std::sync::{Arc, OnceLock};

/// Adapter exposing `Sm75Tokenizer` to `llguidance::toktrie::TokenizerEnv`.
pub struct Sm75TokEnv {
    tokenizer: Arc<Sm75Tokenizer>,
    trie: TokTrie,
}

impl Sm75TokEnv {
    /// Build a `TokTrie` over every token ID in `tokenizer` and wrap it as `Sm75TokEnv`.
    pub fn try_new(tokenizer: Arc<Sm75Tokenizer>) -> Result<Self> {
        let vocab_size = tokenizer.vocab_size();
        if vocab_size == 0 {
            return Err(Sm75Error::InvalidConfig(
                "cannot build Sm75TokEnv for empty tokenizer vocabulary".to_string(),
            ));
        }
        if vocab_size > u32::MAX as usize {
            return Err(Sm75Error::InvalidConfig(format!(
                "tokenizer vocabulary size {vocab_size} exceeds u32::MAX"
            )));
        }

        let sp = tokenizer.special_tokens();
        let mut words = Vec::with_capacity(vocab_size);
        for id in 0..vocab_size {
            let tid = id as u32;
            if let Some(sp_str) = sp.str_of(tid) {
                if matches!(sp_str, TOK_TOOL_CALL_START | TOK_TOOL_CALL_END) {
                    // Exempt `<tool_call>` / `</tool_call>` from SPECIAL_TOKEN_MARKER so Qwen4
                    // native single-token tool delimiters match Lark literals directly.
                    words.push(sp_str.as_bytes().to_vec());
                } else {
                    let mut tagged = Vec::with_capacity(1 + sp_str.len());
                    tagged.push(TokTrie::SPECIAL_TOKEN_MARKER);
                    tagged.extend_from_slice(sp_str.as_bytes());
                    words.push(tagged);
                }
            } else if let Some(bytes) = tokenizer.token_bytes(tid) {
                words.push(bytes);
            } else {
                words.push(Vec::new());
            }
        }

        let eos_id = if sp.is_muse_glimmer() {
            sp.eot
                .filter(|&id| (id as usize) < vocab_size)
                .or_else(|| sp.atem_eot.filter(|&id| (id as usize) < vocab_size))
                .unwrap_or(0)
        } else if (sp.im_end as usize) < vocab_size {
            sp.im_end
        } else if (sp.endoftext as usize) < vocab_size {
            sp.endoftext
        } else {
            0
        };
        let mut eos_tokens: Vec<TokenId> = sp
            .default_stop_token_ids()
            .into_iter()
            .filter(|&id| (id as usize) < vocab_size)
            .collect();
        if !eos_tokens.contains(&eos_id) {
            eos_tokens.push(eos_id);
        }

        let info = TokRxInfo::new(vocab_size as u32, eos_id);
        let trie = TokTrie::from(&info, &words).with_eos_tokens(&eos_tokens);
        Ok(Self { tokenizer, trie })
    }

    /// Wrap this environment as an `llguidance::toktrie::TokEnv`.
    pub fn into_tok_env(self) -> TokEnv {
        Arc::new(self)
    }

    /// Return the underlying `Sm75Tokenizer`.
    pub fn tokenizer(&self) -> &Arc<Sm75Tokenizer> {
        &self.tokenizer
    }
}

impl TokenizerEnv for Sm75TokEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        let sp = self.tokenizer.special_tokens();
        let vocab_size = self.tokenizer.vocab_size();
        let mut out = Vec::new();
        let mut pos = 0usize;
        let open = TOK_TOOL_CALL_START.as_bytes();
        let close = TOK_TOOL_CALL_END.as_bytes();

        let encode_plain = |chunk: &[u8], out: &mut Vec<TokenId>| {
            if chunk.is_empty() {
                return;
            }
            if matches!(self.tokenizer.format(), TokenizerFormat::FallbackByte) {
                out.extend(chunk.iter().map(|&b| b as TokenId));
            } else {
                match std::str::from_utf8(chunk) {
                    Ok(text) => out.extend(self.tokenizer.encode_ordinary(text)),
                    Err(_) => out.extend(
                        self.tokenizer
                            .encode_ordinary(&String::from_utf8_lossy(chunk)),
                    ),
                }
            }
        };

        while pos < s.len() {
            let rem = &s[pos..];
            let next_open = rem.windows(open.len()).position(|w| w == open);
            let next_close = rem.windows(close.len()).position(|w| w == close);
            match (next_open, next_close) {
                (Some(oi), ci) if ci.is_none_or(|c| oi <= c) && (sp.tool_call_start as usize) < vocab_size => {
                    encode_plain(&rem[..oi], &mut out);
                    out.push(sp.tool_call_start);
                    pos += oi + open.len();
                }
                (_, Some(ci)) if (sp.tool_call_end as usize) < vocab_size => {
                    encode_plain(&rem[..ci], &mut out);
                    out.push(sp.tool_call_end);
                    pos += ci + close.len();
                }
                _ => {
                    encode_plain(rem, &mut out);
                    break;
                }
            }
        }
        out
    }
}

/// High-level grammar specification produced by OpenAI / Anthropic request preprocessing.
#[derive(Debug, Clone, PartialEq)]
pub enum GrammarConstraintSpec {
    /// OpenAI `response_format: {"type": "json_object"}`.
    JsonObject,
    /// OpenAI `response_format: {"type": "json_schema", ...}`.
    JsonSchema {
        name: Option<String>,
        schema: Value,
    },
    /// Compiled tool-call JSON Schema + Qwen4 Lark wrapper.
    ToolCall {
        schema: Value,
        lark_grammar: String,
    },
    /// Pure-DFA Lark constraint disallowing `<tool_call>` when `tool_choice == "none"`.
    ForbidToolCalls { lark_grammar: String },
}

impl GrammarConstraintSpec {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::JsonObject => "json_object",
            Self::JsonSchema { .. } => "json_schema",
            Self::ToolCall { .. } => "tool_call",
            Self::ForbidToolCalls { .. } => "forbid_tool_calls",
        }
    }

    /// Convert into an `llguidance::api::TopLevelGrammar`.
    pub fn to_top_level_grammar(&self) -> Result<TopLevelGrammar> {
        match self {
            Self::JsonObject => Ok(TopLevelGrammar::from_json_schema(json!({
                "type": "object"
            }))),
            Self::JsonSchema { schema, .. } => {
                let normalized = normalize_json_schema(schema)?;
                Ok(TopLevelGrammar::from_json_schema(normalized))
            }
            Self::ToolCall { lark_grammar, .. } | Self::ForbidToolCalls { lark_grammar } => {
                Ok(TopLevelGrammar::from_lark(lark_grammar.clone()))
            }
        }
    }
}

/// Prepared structured-output and single-tool constraint handle for a single request.
///
/// Carried alongside request preprocessing so downstream `sm75-engine` (`island.rs`)
/// can instantiate a `CompiledGrammarConstraint` and feed `sm75_core::GrammarMaskHook`
/// into `ModelForward::set_grammar_mask_hook` without changing `executor.rs` signatures.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PreparedRequestConstraints {
    pub grammar_spec: Option<GrammarConstraintSpec>,
    pub tool_choice: ToolChoiceSpec,
    pub parallel_tool_calls: Option<bool>,
    pub single_tool_stop: bool,
    pub prompt_opened_think: bool,
    pub vocab_size: usize,
}

impl PreparedRequestConstraints {
    /// True if either a grammar constraint or `SingleToolStopMask` is active for this request.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.grammar_spec.is_some() || self.single_tool_stop
    }
}

/// Resolve OpenAI/Anthropic `response_format`, `tools`, `tool_choice`, and `parallel_tool_calls`
/// into a validated `PreparedRequestConstraints` using `ParserKind::Qwen4`.
pub fn resolve_request_constraints(
    response_format: Option<&ResponseFormat>,
    tools: &[ToolDefinition],
    tool_choice: &ToolChoiceSpec,
    parallel_tool_calls: Option<bool>,
    prompt_opened_think: bool,
    vocab_size: usize,
) -> Result<PreparedRequestConstraints> {
    resolve_request_constraints_for_parser(
        response_format,
        tools,
        tool_choice,
        parallel_tool_calls,
        prompt_opened_think,
        vocab_size,
        ParserKind::Qwen4,
    )
}

/// Resolve OpenAI/Anthropic `response_format`, `tools`, `tool_choice`, and `parallel_tool_calls`
/// into a validated `PreparedRequestConstraints` for the given `ParserKind`.
pub fn resolve_request_constraints_for_parser(
    response_format: Option<&ResponseFormat>,
    tools: &[ToolDefinition],
    tool_choice: &ToolChoiceSpec,
    parallel_tool_calls: Option<bool>,
    prompt_opened_think: bool,
    vocab_size: usize,
    parser_kind: ParserKind,
) -> Result<PreparedRequestConstraints> {
    let tool_plan =
        compile_tool_grammar_for_parser(tools, tool_choice, parallel_tool_calls, parser_kind)?;
    let rf_spec = match response_format {
        None | Some(ResponseFormat::Text) => None,
        Some(ResponseFormat::JsonObject) => Some(GrammarConstraintSpec::JsonObject),
        Some(ResponseFormat::JsonSchema { json_schema }) => {
            let schema = json_schema.schema.as_ref().ok_or_else(|| {
                Sm75Error::InvalidConfig(
                    "response_format.json_schema.schema is required when type='json_schema'"
                        .to_string(),
                )
            })?;
            let normalized = normalize_json_schema(schema)?;
            Some(GrammarConstraintSpec::JsonSchema {
                name: json_schema.name.clone(),
                schema: normalized,
            })
        }
    };

    // Muse ATEM streams are framed with ` to=self|commentary|user|<tool><|message|>` and use
    // non-strict-XML `<atem:function_calls>` blocks, so neither Qwen XML/forbid grammars, nor
    // bare position-0 JSON masks, nor Qwen `</tool_call>` SingleToolStopMask may be applied.
    // Request validation above still rejects missing schemas or unknown forced tool names.
    if parser_kind == ParserKind::MuseGlimmer {
        return Ok(PreparedRequestConstraints {
            grammar_spec: None,
            tool_choice: tool_choice.clone(),
            parallel_tool_calls,
            single_tool_stop: false,
            prompt_opened_think: false,
            vocab_size,
        });
    }

    // Explicit forced tool calls take precedence over response_format; `forbid_tool_calls`
    // only applies when no stricter JSON response_format is active.
    let grammar_spec = match tool_plan {
        ToolGrammarPlan::ToolCallJsonSchema {
            schema,
            lark_grammar,
            ..
        } => Some(GrammarConstraintSpec::ToolCall {
            schema,
            lark_grammar,
        }),
        ToolGrammarPlan::ForbidToolCalls { lark_grammar } => {
            rf_spec.or(Some(GrammarConstraintSpec::ForbidToolCalls { lark_grammar }))
        }
        ToolGrammarPlan::Unconstrained => rf_spec,
    };

    let single_tool_stop = parallel_tool_calls == Some(false)
        && !tools.is_empty()
        && !matches!(tool_choice, ToolChoiceSpec::None);

    Ok(PreparedRequestConstraints {
        grammar_spec,
        tool_choice: tool_choice.clone(),
        parallel_tool_calls,
        single_tool_stop,
        prompt_opened_think,
        vocab_size,
    })
}

/// Lazily initialized, reusable `llguidance::ParserFactory` bound to one `Sm75Tokenizer`.
pub struct GrammarCompiler {
    tokenizer: Arc<Sm75Tokenizer>,
    factory: OnceLock<std::result::Result<Arc<ParserFactory>, String>>,
}

impl GrammarCompiler {
    pub fn new(tokenizer: Arc<Sm75Tokenizer>) -> Self {
        Self {
            tokenizer,
            factory: OnceLock::new(),
        }
    }

    /// Return (or lazily construct) the shared `llguidance::ParserFactory`.
    pub fn parser_factory(&self) -> Result<Arc<ParserFactory>> {
        let res = self.factory.get_or_init(|| {
            let env = Sm75TokEnv::try_new(Arc::clone(&self.tokenizer))
                .map_err(|e| e.to_string())?
                .into_tok_env();
            ParserFactory::new_simple(&env)
                .map(Arc::new)
                .map_err(|e| format!("failed to build llguidance ParserFactory: {e}"))
        });
        res.clone().map_err(Sm75Error::InvalidConfig)
    }

    /// Compile a `GrammarConstraintSpec` into a live `CompiledGrammarConstraint`.
    pub fn compile(
        &self,
        spec: GrammarConstraintSpec,
        prompt_opened_think: bool,
        single_tool_stop: bool,
    ) -> Result<CompiledGrammarConstraint> {
        let factory = self.parser_factory()?;
        let top_level = spec.to_top_level_grammar()?;
        let parser = factory
            .create_parser(top_level)
            .map_err(|e| Sm75Error::InvalidConfig(format!("failed to compile grammar: {e}")))?;
        let constraint = Constraint::new(parser);
        let single_mask = single_tool_stop.then(|| {
            SingleToolStopMask::from_tokenizer(&self.tokenizer)
                .with_initial_thinking(prompt_opened_think)
        });
        Ok(CompiledGrammarConstraint::from_parts(
            spec,
            Some(constraint),
            &self.tokenizer,
            prompt_opened_think,
            single_mask,
        ))
    }

    /// Instantiate a `CompiledGrammarConstraint` from `PreparedRequestConstraints`
    /// (returns `Ok(None)` when neither grammar nor `SingleToolStopMask` is enabled).
    pub fn compile_prepared(
        &self,
        prepared: &PreparedRequestConstraints,
    ) -> Result<Option<CompiledGrammarConstraint>> {
        if let Some(spec) = prepared.grammar_spec.clone() {
            return self
                .compile(spec, prepared.prompt_opened_think, prepared.single_tool_stop)
                .map(Some);
        }
        if prepared.single_tool_stop {
            let mask = SingleToolStopMask::from_tokenizer(&self.tokenizer)
                .with_initial_thinking(prepared.prompt_opened_think);
            return Ok(Some(CompiledGrammarConstraint::single_tool_only(
                &self.tokenizer,
                mask,
                prepared.prompt_opened_think,
            )));
        }
        Ok(None)
    }

    /// Validate that a prepared grammar spec compiles cleanly without retaining session state.
    pub fn validate_prepared(&self, prepared: &PreparedRequestConstraints) -> Result<()> {
        if let Some(spec) = &prepared.grammar_spec {
            let top_level = spec.to_top_level_grammar()?;
            let factory = self.parser_factory()?;
            let _ = factory.create_parser(top_level).map_err(|e| {
                Sm75Error::InvalidConfig(format!("invalid grammar/schema constraint: {e}"))
            })?;
        }
        Ok(())
    }
}

/// Result of advancing a `CompiledGrammarConstraint` with one sampled token.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConstraintStepOutcome {
    pub bypassed_thinking: bool,
    pub triggered_single_tool_stop: bool,
    pub stop: bool,
    pub ff_tokens: Vec<u32>,
}

/// Stateful per-sequence constrained decoding controller wrapping `llguidance::Constraint`,
/// `<think>...</think>` bypass tracking, and optional `SingleToolStopMask`.
pub struct CompiledGrammarConstraint {
    spec: Option<GrammarConstraintSpec>,
    constraint: Option<Constraint>,
    vocab_size: usize,
    eos_mask: Arc<[u32]>,
    think_start_id: Option<u32>,
    allow_think_bypass: bool,
    in_thinking: bool,
    saw_think_end: bool,
    has_committed_constraint_token: bool,
    think_open_win: TagWindow,
    think_close_win: TagWindow,
    single_tool_mask: Option<SingleToolStopMask>,
    finished: bool,
}

impl CompiledGrammarConstraint {
    fn resolve_think_start_id(tokenizer: &Sm75Tokenizer) -> Option<u32> {
        let sp = tokenizer.special_tokens();
        let tid = sp.think_start;
        (sp.str_of(tid) == Some(TOK_THINK_START) && (tid as usize) < tokenizer.vocab_size())
            .then_some(tid)
    }

    fn from_parts(
        spec: GrammarConstraintSpec,
        constraint: Option<Constraint>,
        tokenizer: &Sm75Tokenizer,
        prompt_opened_think: bool,
        single_tool_mask: Option<SingleToolStopMask>,
    ) -> Self {
        let vocab_size = tokenizer.vocab_size();
        let eos_ids = tokenizer.special_tokens().default_stop_token_ids();
        Self {
            spec: Some(spec),
            constraint,
            vocab_size,
            eos_mask: build_allow_list_bitmask(vocab_size, &eos_ids),
            think_start_id: Self::resolve_think_start_id(tokenizer),
            allow_think_bypass: true,
            in_thinking: prompt_opened_think,
            saw_think_end: false,
            has_committed_constraint_token: false,
            think_open_win: TagWindow::new(TOK_THINK_START),
            think_close_win: TagWindow::new(TOK_THINK_END),
            single_tool_mask,
            finished: false,
        }
    }

    /// Create a zero-BPE-distortion constraint enforcing only `SingleToolStopMask`.
    pub fn single_tool_only(
        tokenizer: &Sm75Tokenizer,
        single_tool_mask: SingleToolStopMask,
        prompt_opened_think: bool,
    ) -> Self {
        let vocab_size = tokenizer.vocab_size();
        let eos_ids = tokenizer.special_tokens().default_stop_token_ids();
        Self {
            spec: None,
            constraint: None,
            vocab_size,
            eos_mask: build_allow_list_bitmask(vocab_size, &eos_ids),
            think_start_id: Self::resolve_think_start_id(tokenizer),
            allow_think_bypass: true,
            in_thinking: prompt_opened_think,
            saw_think_end: false,
            has_committed_constraint_token: false,
            think_open_win: TagWindow::new(TOK_THINK_START),
            think_close_win: TagWindow::new(TOK_THINK_END),
            single_tool_mask: Some(single_tool_mask),
            finished: false,
        }
    }

    /// Toggle whether `<think>...</think>` reasoning segments bypass grammar masking.
    pub fn with_think_bypass(mut self, allow: bool) -> Self {
        self.allow_think_bypass = allow;
        if !allow {
            self.in_thinking = false;
        }
        self
    }

    #[inline]
    pub fn spec(&self) -> Option<&GrammarConstraintSpec> {
        self.spec.as_ref()
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    pub fn is_in_thinking(&self) -> bool {
        self.in_thinking
    }

    #[inline]
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Compute the compact `Arc<[u32]>` vocabulary bitmask for the next sampling step.
    ///
    /// Returns `Ok(None)` when generation should be unconstrained (e.g., while inside `<think>`
    /// or before the first `</tool_call>` when using `SingleToolStopMask` only).
    pub fn compute_mask(&mut self) -> Result<Option<Arc<[u32]>>> {
        if let Some(single) = &self.single_tool_mask {
            if let Some(eos) = single.active_mask() {
                self.finished = true;
                return Ok(Some(eos));
            }
        }
        if self.finished {
            return Ok(Some(Arc::clone(&self.eos_mask)));
        }
        if self.allow_think_bypass && self.in_thinking {
            return Ok(None);
        }
        let Some(constraint) = self.constraint.as_mut() else {
            return Ok(None);
        };

        let step = constraint
            .compute_mask()
            .map_err(|e| Sm75Error::InvalidConfig(format!("llguidance compute_mask failed: {e}")))?;
        if step.is_stop() {
            self.finished = true;
            return Ok(Some(Arc::clone(&self.eos_mask)));
        }

        let Some(sample_mask) = step.sample_mask.as_ref() else {
            if let Some(splice) = step.unconditional_splice() {
                if let Some(&forced_tok) = splice.ff_tokens.first() {
                    return Ok(Some(build_allow_list_bitmask(self.vocab_size, &[forced_tok])));
                }
            }
            // Fail-closed: never drop grammar constraints when sample_mask is absent without stop.
            self.finished = true;
            return Ok(Some(Arc::clone(&self.eos_mask)));
        };
        let words_len = GrammarMaskHook::words_for_vocab(self.vocab_size);
        let mut packed = vec![0u32; words_len];
        let src = sample_mask.as_slice();
        let copy_len = src.len().min(words_len);
        packed[..copy_len].copy_from_slice(&src[..copy_len]);

        // Allow opening `<think>` before any grammar token has been committed (e.g. Qwen3.8).
        if self.allow_think_bypass && !self.saw_think_end && !self.has_committed_constraint_token {
            if let Some(think_id) = self.think_start_id {
                let idx = think_id as usize;
                if idx < self.vocab_size {
                    packed[idx / 32] |= 1u32 << (idx % 32);
                }
            }
        }
        Ok(Some(Arc::from(packed)))
    }

    /// Compute the next-step mask and install it into a `sm75_core::GrammarMaskHook`.
    pub fn compute_mask_hook(&mut self, slot: usize, num_slots: usize) -> Result<GrammarMaskHook> {
        let mut hook = GrammarMaskHook::new(self.vocab_size, num_slots.max(slot + 1));
        if let Some(mask) = self.compute_mask()? {
            hook.set_slot_mask(slot, Some(mask));
        }
        Ok(hook)
    }

    /// Advance internal thinking bypass, `SingleToolStopMask`, and `llguidance::Constraint`
    /// with one sampled `token_id`.
    pub fn commit_token(
        &mut self,
        token_id: u32,
        tokenizer: &Sm75Tokenizer,
    ) -> Result<ConstraintStepOutcome> {
        let mut outcome = ConstraintStepOutcome::default();

        if let Some(single) = self.single_tool_mask.as_mut() {
            if single.observe_token(token_id, tokenizer) {
                outcome.triggered_single_tool_stop = true;
                outcome.stop = true;
                self.finished = true;
                return Ok(outcome);
            }
        }

        let sp = tokenizer.special_tokens();
        let tok_bytes: Vec<u8> = if let Some(sp_str) = sp.str_of(token_id) {
            sp_str.as_bytes().to_vec()
        } else {
            tokenizer.token_bytes(token_id).unwrap_or_default()
        };

        if self.allow_think_bypass && self.in_thinking {
            if self.think_close_win.push_bytes(&tok_bytes) {
                self.in_thinking = false;
                self.saw_think_end = true;
                self.think_open_win.reset();
            }
            outcome.bypassed_thinking = true;
            return Ok(outcome);
        }

        if self.allow_think_bypass
            && !self.saw_think_end
            && !self.has_committed_constraint_token
            && (Some(token_id) == self.think_start_id
                || self.think_open_win.push_bytes(&tok_bytes))
        {
            self.in_thinking = true;
            self.think_close_win.reset();
            outcome.bypassed_thinking = true;
            return Ok(outcome);
        }

        let Some(constraint) = self.constraint.as_mut() else {
            return Ok(outcome);
        };
        let commit_res = constraint
            .commit_token(Some(token_id))
            .map_err(|e| Sm75Error::InvalidConfig(format!("llguidance commit_token failed: {e}")))?;
        self.has_committed_constraint_token = true;
        outcome.stop = commit_res.stop;
        outcome.ff_tokens = commit_res.ff_tokens;
        if commit_res.stop {
            self.finished = true;
        }
        Ok(outcome)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::JsonSchemaConfig;

    #[test]
    fn resolve_request_constraints_merges_response_format_and_tools() {
        let tools = vec![ToolDefinition::function(
            "read_file",
            "Read a file",
            json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }),
        )];

        let rf = ResponseFormat::JsonSchema {
            json_schema: JsonSchemaConfig {
                name: Some("answer".to_string()),
                schema: Some(json!({
                    "type": "object",
                    "properties": { "ok": { "type": "boolean" } },
                    "required": ["ok"]
                })),
                ..Default::default()
            },
        };
        let p_schema = resolve_request_constraints(
            Some(&rf),
            &tools,
            &ToolChoiceSpec::Auto,
            Some(false),
            true,
            248_320,
        )
        .unwrap();
        assert!(p_schema.is_active());
        assert!(p_schema.single_tool_stop);
        assert!(matches!(
            p_schema.grammar_spec,
            Some(GrammarConstraintSpec::JsonSchema { .. })
        ));

        let p_forced = resolve_request_constraints(
            Some(&rf),
            &tools,
            &ToolChoiceSpec::Function("read_file".to_string()),
            Some(false),
            false,
            248_320,
        )
        .unwrap();
        assert!(matches!(
            p_forced.grammar_spec,
            Some(GrammarConstraintSpec::ToolCall { .. })
        ));

        let missing_schema = ResponseFormat::JsonSchema {
            json_schema: JsonSchemaConfig::default(),
        };
        assert!(resolve_request_constraints(
            Some(&missing_schema),
            &[],
            &ToolChoiceSpec::Auto,
            None,
            false,
            248_320,
        )
        .is_err());
    }

    #[test]
    fn compiled_grammar_bypasses_think_and_resumes_json_schema() {
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let sp = tok.special_tokens();
        let compiler = GrammarCompiler::new(Arc::clone(&tok));
        let spec = GrammarConstraintSpec::JsonSchema {
            name: Some("obj".to_string()),
            schema: json!({
                "type": "object",
                "properties": { "x": { "type": "integer" } },
                "required": ["x"],
                "additionalProperties": false
            }),
        };

        let mut c = compiler.compile(spec, true, false).unwrap();
        assert!(c.is_in_thinking());
        // Inside `<think>`: completely unconstrained.
        assert!(c.compute_mask().unwrap().is_none());

        for b in "free reasoning with non-json {invalid}".bytes() {
            let out = c.commit_token(b as u32, &tok).unwrap();
            assert!(out.bypassed_thinking);
            assert!(!out.stop);
        }
        // Close thinking -> immediately resumes strict JSON Schema constraint.
        let closed = c.commit_token(sp.think_end, &tok).unwrap();
        assert!(closed.bypassed_thinking);
        assert!(!c.is_in_thinking());

        let hook = c.compute_mask_hook(0, 1).unwrap();
        assert!(hook.is_token_allowed(0, b'{' as usize));
        assert!(!hook.is_token_allowed(0, b'a' as usize));
    }

    #[test]
    fn compiled_grammar_allows_optional_think_open_before_json_start() {
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let sp = tok.special_tokens();
        let compiler = GrammarCompiler::new(Arc::clone(&tok));
        let mut c = compiler
            .compile(GrammarConstraintSpec::JsonObject, false, false)
            .unwrap();

        // Step 0 permits `{` (JSON) OR `<think>` (optional reasoning), forbidding prose `a`.
        let hook0 = c.compute_mask_hook(0, 1).unwrap();
        assert!(hook0.is_token_allowed(0, b'{' as usize));
        assert!(hook0.is_token_allowed(0, sp.think_start as usize));
        assert!(!hook0.is_token_allowed(0, b'a' as usize));

        // Choosing `<think>` bypasses grammar until `</think>`.
        assert!(c.commit_token(sp.think_start, &tok).unwrap().bypassed_thinking);
        assert!(c.compute_mask().unwrap().is_none());
        assert!(c.commit_token(sp.think_end, &tok).unwrap().bypassed_thinking);

        // After `</think>`, `<think>` is no longer allowed; strictly JSON.
        let hook1 = c.compute_mask_hook(0, 1).unwrap();
        assert!(hook1.is_token_allowed(0, b'{' as usize));
        assert!(!hook1.is_token_allowed(0, sp.think_start as usize));
    }

    #[test]
    fn resolve_request_constraints_for_parser_builds_native_xml_tool_grammar() {
        let tools = vec![ToolDefinition::function(
            "read_file",
            "Read a file",
            json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }),
        )];
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let compiler = GrammarCompiler::new(Arc::clone(&tok));

        for kind in [ParserKind::Qwen4, ParserKind::Qwen3Coder] {
            let prep = resolve_request_constraints_for_parser(
                None,
                &tools,
                &ToolChoiceSpec::Function("read_file".to_string()),
                Some(false),
                false,
                tok.vocab_size(),
                kind,
            )
            .unwrap();
            match &prep.grammar_spec {
                Some(GrammarConstraintSpec::ToolCall { lark_grammar, .. }) => {
                    assert!(lark_grammar.contains("<function=read_file>\\n"));
                    assert!(lark_grammar.contains("<parameter=path>\\n"));
                }
                other => panic!("expected XML ToolCall spec for {kind:?}, got {other:?}"),
            }
            let compiled = compiler.compile_prepared(&prep).unwrap();
            assert!(compiled.is_some());
        }

        // Muse ATEM validates schema/tool_choice but skips Qwen XML and `</tool_call>` masks.
        let rf = ResponseFormat::JsonSchema {
            json_schema: JsonSchemaConfig {
                name: Some("ans".to_string()),
                schema: Some(json!({"type": "object", "properties": {"ok": {"type": "boolean"}}})),
                ..Default::default()
            },
        };
        let muse_prep = resolve_request_constraints_for_parser(
            Some(&rf),
            &tools,
            &ToolChoiceSpec::Function("read_file".to_string()),
            Some(false),
            true,
            202_048,
            ParserKind::MuseGlimmer,
        )
        .unwrap();
        assert!(!muse_prep.is_active());
        assert!(muse_prep.grammar_spec.is_none());
        assert!(!muse_prep.single_tool_stop);
        assert!(!muse_prep.prompt_opened_think);

        // tool_choice="none" MUST disable SingleToolStopMask even when parallel_tool_calls=false.
        let none_prep = resolve_request_constraints_for_parser(
            None,
            &tools,
            &ToolChoiceSpec::None,
            Some(false),
            false,
            tok.vocab_size(),
            ParserKind::Qwen4,
        )
        .unwrap();
        assert!(!none_prep.single_tool_stop);

        // Leading whitespace right after </think> before <tool_call> is permitted by XML tool grammar.
        let forced = resolve_request_constraints_for_parser(
            None,
            &tools,
            &ToolChoiceSpec::Function("read_file".to_string()),
            Some(false),
            true,
            tok.vocab_size(),
            ParserKind::Qwen4,
        )
        .unwrap();
        let mut c = compiler.compile_prepared(&forced).unwrap().unwrap();
        let sp = tok.special_tokens();
        assert!(c.commit_token(sp.think_end, &tok).unwrap().bypassed_thinking);
        for tid in tok.encode(
            "\n\n<tool_call>\n<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n</function>\n</tool_call>",
            true,
        ) {
            let mask = c.compute_mask().unwrap().expect("expected mask");
            assert_ne!((mask[tid as usize / 32] >> (tid as usize % 32)) & 1, 0);
            c.commit_token(tid, &tok).unwrap();
        }
        assert!(c.is_finished());
    }
}
