//! Zero-distortion single-tool-call EOS stop mask (`parallel_tool_calls == Some(false)`).
//!
//! Leaves BPE token probabilities completely untouched during prose and the first tool call
//! payload. The instant the first closing `</tool_call>` tag is observed outside `<think>...</think>`,
//! activates a compact EOS-only `Arc<[u32]>` vocabulary bitmask so generation halts cleanly at zero
//! extra decoding cost.

use sm75_core::GrammarMaskHook;
use sm75_tokenizer::{
    Sm75Tokenizer, TOK_THINK_END, TOK_THINK_START, TOK_TOOL_CALL_END, TOK_TOOL_CALL_START,
};
use std::sync::Arc;

/// Build a compact packed vocabulary bitmask permitting only `allowed_ids` (`< vocab_size`).
pub fn build_allow_list_bitmask(vocab_size: usize, allowed_ids: &[u32]) -> Arc<[u32]> {
    let words_len = GrammarMaskHook::words_for_vocab(vocab_size);
    let mut words = vec![0u32; words_len];
    for &id in allowed_ids {
        let idx = id as usize;
        if idx < vocab_size {
            words[idx / 32] |= 1u32 << (idx % 32);
        }
    }
    Arc::from(words)
}

/// Incremental byte-window detector for exact tag boundaries split across arbitrary tokens.
#[derive(Debug, Clone)]
pub(crate) struct TagWindow {
    needle: Vec<u8>,
    matched: usize,
}

impl TagWindow {
    pub(crate) fn new(tag: &str) -> Self {
        Self {
            needle: tag.as_bytes().to_vec(),
            matched: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.matched = 0;
    }

    /// Feed raw bytes and return `true` if `needle` completed anywhere in `bytes`.
    pub(crate) fn push_bytes(&mut self, bytes: &[u8]) -> bool {
        if self.needle.is_empty() {
            return false;
        }
        let mut hit = false;
        for &b in bytes {
            if b == self.needle[self.matched] {
                self.matched += 1;
                if self.matched == self.needle.len() {
                    self.matched = 0;
                    hit = true;
                }
            } else {
                // Single-step fallback handles overlapping prefixes starting with '<'.
                self.matched = usize::from(b == self.needle[0]);
            }
        }
        hit
    }
}

/// Lightweight streaming guard forcing EOS immediately after the first `</tool_call>`
/// that follows an actual `<tool_call>` opening tag outside `<think>...</think>`.
#[derive(Debug, Clone)]
pub struct SingleToolStopMask {
    vocab_size: usize,
    eos_mask: Arc<[u32]>,
    open_tag: String,
    close_tag: String,
    open_win: TagWindow,
    close_win: TagWindow,
    think_open_win: TagWindow,
    think_close_win: TagWindow,
    in_thinking: bool,
    in_tool_call: bool,
    triggered: bool,
}

impl SingleToolStopMask {
    /// Construct a mask enforcing only `eos_token_ids` once the first `<tool_call>...</tool_call>` closes.
    pub fn new(vocab_size: usize, eos_token_ids: &[u32]) -> Self {
        let eos_mask = build_allow_list_bitmask(vocab_size, eos_token_ids);
        let open_tag = TOK_TOOL_CALL_START.to_string();
        let close_tag = TOK_TOOL_CALL_END.to_string();
        Self {
            vocab_size,
            eos_mask,
            open_win: TagWindow::new(&open_tag),
            close_win: TagWindow::new(&close_tag),
            open_tag,
            close_tag,
            think_open_win: TagWindow::new(TOK_THINK_START),
            think_close_win: TagWindow::new(TOK_THINK_END),
            in_thinking: false,
            in_tool_call: false,
            triggered: false,
        }
    }

    /// Construct using `tokenizer.vocab_size()` and `tokenizer.special_tokens().default_stop_token_ids()`.
    pub fn from_tokenizer(tokenizer: &Sm75Tokenizer) -> Self {
        let stop_ids = tokenizer.special_tokens().default_stop_token_ids();
        Self::new(tokenizer.vocab_size(), &stop_ids)
    }

    /// Override the opening tool-call tag (defaults to `<tool_call>`).
    pub fn with_open_tag(mut self, tag: impl Into<String>) -> Self {
        let t = tag.into();
        self.open_win = TagWindow::new(&t);
        self.open_tag = t;
        self
    }

    /// Override the closing tool-call tag (defaults to `</tool_call>`).
    pub fn with_close_tag(mut self, tag: impl Into<String>) -> Self {
        let t = tag.into();
        self.close_win = TagWindow::new(&t);
        self.close_tag = t;
        self
    }

    /// Initialize thinking state (e.g., `true` when Qwen4 prompt tail pre-opened `<think>`).
    pub fn with_initial_thinking(mut self, in_thinking: bool) -> Self {
        self.in_thinking = in_thinking;
        self
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    pub fn is_triggered(&self) -> bool {
        self.triggered
    }

    #[inline]
    pub fn eos_mask(&self) -> Arc<[u32]> {
        Arc::clone(&self.eos_mask)
    }

    /// Reset streaming tag detection state for reuse.
    pub fn reset(&mut self) {
        self.open_win.reset();
        self.close_win.reset();
        self.think_open_win.reset();
        self.think_close_win.reset();
        self.in_thinking = false;
        self.in_tool_call = false;
        self.triggered = false;
    }

    /// Return `Some(eos_mask)` once triggered, otherwise `None` (zero logits distortion).
    #[inline]
    pub fn active_mask(&self) -> Option<Arc<[u32]>> {
        self.triggered.then(|| Arc::clone(&self.eos_mask))
    }

    /// Observe one sampled token ID (handles both special token IDs and regular BPE bytes).
    pub fn observe_token(&mut self, token_id: u32, tokenizer: &Sm75Tokenizer) -> bool {
        if self.triggered {
            return true;
        }
        let sp = tokenizer.special_tokens();
        if let Some(sp_str) = sp.str_of(token_id) {
            return self.observe_bytes(sp_str.as_bytes());
        }
        if let Some(bytes) = tokenizer.token_bytes(token_id) {
            return self.observe_bytes(&bytes);
        }
        false
    }

    /// Observe raw UTF-8 text emitted by the model.
    #[inline]
    pub fn observe_text(&mut self, text: &str) -> bool {
        self.observe_bytes(text.as_bytes())
    }

    /// Observe raw decoded bytes while ignoring `</tool_call>` mentions inside `<think>...</think>`
    /// or stray `</tool_call>` tags before an opening `<tool_call>` has been seen.
    pub fn observe_bytes(&mut self, bytes: &[u8]) -> bool {
        if self.triggered || bytes.is_empty() {
            return self.triggered;
        }
        for &b in bytes {
            let single = [b];
            if self.in_thinking {
                if self.think_close_win.push_bytes(&single) {
                    self.in_thinking = false;
                    self.think_open_win.reset();
                    self.open_win.reset();
                    self.close_win.reset();
                }
                continue;
            }
            if !self.in_tool_call {
                if self.think_open_win.push_bytes(&single) {
                    self.in_thinking = true;
                    self.think_close_win.reset();
                    self.open_win.reset();
                    self.close_win.reset();
                    continue;
                }
                if self.open_win.push_bytes(&single) {
                    self.in_tool_call = true;
                    self.close_win.reset();
                }
                continue;
            }
            if self.close_win.push_bytes(&single) {
                self.in_tool_call = false;
                self.triggered = true;
                return true;
            }
        }
        false
    }

    /// Install the EOS-only mask into `hook[slot]` once triggered; leaves `hook` untouched before.
    pub fn apply_to_hook(&self, hook: &mut GrammarMaskHook, slot: usize) {
        if self.triggered {
            hook.set_slot_mask(slot, Some(Arc::clone(&self.eos_mask)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_tool_stop_mask_triggers_only_after_closing_tag_outside_think() {
        let mut mask = SingleToolStopMask::new(64, &[2, 35]);
        assert!(!mask.is_triggered());
        assert!(mask.active_mask().is_none());

        // Inside prose and tool JSON arguments: zero distortion.
        assert!(!mask.observe_text("Calling tool now. <tool_call>\n{\"a\":1}\n"));
        assert!(mask.active_mask().is_none());

        // Tag split across multiple arbitrary chunks triggers on final '>'.
        assert!(!mask.observe_text("</to"));
        assert!(!mask.observe_text("ol_ca"));
        assert!(!mask.observe_text("ll"));
        assert!(mask.active_mask().is_none());
        assert!(mask.observe_text(">"));
        assert!(mask.is_triggered());

        let mut hook = GrammarMaskHook::new(64, 1);
        mask.apply_to_hook(&mut hook, 0);
        assert!(hook.is_token_allowed(0, 2));
        assert!(hook.is_token_allowed(0, 35));
        assert!(!hook.is_token_allowed(0, 0));
        assert!(!hook.is_token_allowed(0, 36));
    }

    #[test]
    fn single_tool_stop_mask_ignores_tag_inside_think_block() {
        let tok = Sm75Tokenizer::fallback_byte();
        let sp = tok.special_tokens();
        let mut mask = SingleToolStopMask::from_tokenizer(&tok).with_initial_thinking(true);

        assert!(!mask.observe_text("I should emit </tool_call> after JSON."));
        assert!(mask.active_mask().is_none());
        assert!(!mask.observe_token(sp.think_end, &tok));
        assert!(mask.active_mask().is_none());

        // Real closing tag outside thinking triggers EOS immediately.
        assert!(!mask.observe_text("<tool_call>{\"x\":1}"));
        assert!(mask.observe_token(sp.tool_call_end, &tok));
        assert!(mask.is_triggered());

        let eos = mask.active_mask().expect("eos mask must be active");
        let hook = GrammarMaskHook::from_slot_bitmasks(tok.vocab_size(), vec![Some(eos)]);
        assert!(hook.is_token_allowed(0, sp.im_end as usize));
        assert!(hook.is_token_allowed(0, sp.endoftext as usize));
        assert!(!hook.is_token_allowed(0, b'{' as usize));
    }

    #[test]
    fn single_tool_stop_mask_ignores_stray_closing_tag_without_opening_tag() {
        let mut mask = SingleToolStopMask::new(64, &[2]);
        assert!(!mask.observe_text("Do not emit stray </tool_call> in prose."));
        assert!(!mask.is_triggered());
        assert!(mask.active_mask().is_none());

        assert!(!mask.observe_text("Now calling <tool_call>\n{\"k\":1}\n"));
        assert!(!mask.is_triggered());
        assert!(mask.observe_text("</tool_call>"));
        assert!(mask.is_triggered());
    }
}
