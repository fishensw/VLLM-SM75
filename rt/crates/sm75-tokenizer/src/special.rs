use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Special token registry for Qwen4-35B-A3B and Qwen3.8-27B tokenizers.
///
/// Defaults match Qwen3 / Qwen3.8 / Qwen4 checkpoints and are automatically
/// updated from `added_tokens` when loading a HuggingFace `tokenizer.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpecialTokens {
    pub endoftext: u32,
    pub im_start: u32,
    pub im_end: u32,
    pub vision_start: u32,
    pub vision_end: u32,
    pub image_pad: u32,
    pub video_pad: u32,
    pub tool_call_start: u32,
    pub tool_call_end: u32,
    pub tool_response_start: u32,
    pub tool_response_end: u32,
    pub think_start: u32,
    pub think_end: u32,
    pub mask: u32,
    pub fim_prefix: u32,
    pub fim_middle: u32,
    pub fim_suffix: u32,
    /// Complete special-token string -> token ID lookup table.
    pub str_to_id: HashMap<String, u32>,
    /// Complete token ID -> special-token string lookup table.
    pub id_to_str: HashMap<u32, String>,
}

pub const TOK_ENDOFTEXT: &str = "<|endoftext|>";
pub const TOK_IM_START: &str = "<|im_start|>";
pub const TOK_IM_END: &str = "<|im_end|>";
pub const TOK_VISION_START: &str = "<|vision_start|>";
pub const TOK_VISION_END: &str = "<|vision_end|>";
pub const TOK_IMAGE_PAD: &str = "<|image_pad|>";
pub const TOK_VIDEO_PAD: &str = "<|video_pad|>";
pub const TOK_TOOL_CALL_START: &str = "<tool_call>";
pub const TOK_TOOL_CALL_END: &str = "</tool_call>";
pub const TOK_TOOL_RESPONSE_START: &str = "<tool_response>";
pub const TOK_TOOL_RESPONSE_END: &str = "</tool_response>";
pub const TOK_THINK_START: &str = "<think>";
pub const TOK_THINK_END: &str = "</think>";
pub const TOK_MASK: &str = "<|MASK|>";
pub const TOK_FIM_PREFIX: &str = "<|fim_prefix|>";
pub const TOK_FIM_MIDDLE: &str = "<|fim_middle|>";
pub const TOK_FIM_SUFFIX: &str = "<|fim_suffix|>";

impl Default for SpecialTokens {
    fn default() -> Self {
        Self::qwen4_default()
    }
}

impl SpecialTokens {
    /// Built-in Qwen4 / Qwen3.8 special token registry.
    pub fn qwen4_default() -> Self {
        let mut s = Self {
            endoftext: 151_643,
            im_start: 151_644,
            im_end: 151_645,
            vision_start: 151_652,
            vision_end: 151_653,
            image_pad: 151_655,
            video_pad: 151_656,
            tool_call_start: 151_657,
            tool_call_end: 151_658,
            fim_prefix: 151_659,
            fim_middle: 151_660,
            fim_suffix: 151_661,
            tool_response_start: 151_665,
            tool_response_end: 151_666,
            think_start: 151_667,
            think_end: 151_668,
            mask: 151_669,
            str_to_id: HashMap::new(),
            id_to_str: HashMap::new(),
        };
        s.rebuild_tables();
        s
    }

    fn rebuild_tables(&mut self) {
        let defaults = [
            (TOK_ENDOFTEXT, self.endoftext),
            (TOK_IM_START, self.im_start),
            (TOK_IM_END, self.im_end),
            (TOK_VISION_START, self.vision_start),
            (TOK_VISION_END, self.vision_end),
            (TOK_IMAGE_PAD, self.image_pad),
            (TOK_VIDEO_PAD, self.video_pad),
            (TOK_TOOL_CALL_START, self.tool_call_start),
            (TOK_TOOL_CALL_END, self.tool_call_end),
            (TOK_FIM_PREFIX, self.fim_prefix),
            (TOK_FIM_MIDDLE, self.fim_middle),
            (TOK_FIM_SUFFIX, self.fim_suffix),
            (TOK_TOOL_RESPONSE_START, self.tool_response_start),
            (TOK_TOOL_RESPONSE_END, self.tool_response_end),
            (TOK_THINK_START, self.think_start),
            (TOK_THINK_END, self.think_end),
            (TOK_MASK, self.mask),
        ];
        for (tok, id) in defaults {
            self.str_to_id.insert(tok.to_string(), id);
            self.id_to_str.insert(id, tok.to_string());
        }
    }

    /// Clear default lookup maps prior to loading authoritative added_tokens from a checkpoint.
    /// Prevents stale Qwen3 default IDs (`151643..151669`) from colliding with regular Qwen4 BPE tokens (`0..248043`).
    pub fn clear_tables(&mut self) {
        self.str_to_id.clear();
        self.id_to_str.clear();
    }

    /// Register or override a special token from a loaded tokenizer file.
    pub fn register(&mut self, token: &str, id: u32) {
        if let Some(old_id) = self.str_to_id.insert(token.to_string(), id) {
            if old_id != id {
                self.id_to_str.remove(&old_id);
            }
        }
        self.id_to_str.insert(id, token.to_string());
        match token {
            TOK_ENDOFTEXT => self.endoftext = id,
            TOK_IM_START => self.im_start = id,
            TOK_IM_END => self.im_end = id,
            TOK_VISION_START => self.vision_start = id,
            TOK_VISION_END => self.vision_end = id,
            TOK_IMAGE_PAD => self.image_pad = id,
            TOK_VIDEO_PAD => self.video_pad = id,
            TOK_TOOL_CALL_START => self.tool_call_start = id,
            TOK_TOOL_CALL_END => self.tool_call_end = id,
            TOK_TOOL_RESPONSE_START => self.tool_response_start = id,
            TOK_TOOL_RESPONSE_END => self.tool_response_end = id,
            TOK_THINK_START => self.think_start = id,
            TOK_THINK_END => self.think_end = id,
            TOK_MASK => self.mask = id,
            TOK_FIM_PREFIX => self.fim_prefix = id,
            TOK_FIM_MIDDLE => self.fim_middle = id,
            TOK_FIM_SUFFIX => self.fim_suffix = id,
            _ => {}
        }
    }

    /// Lookup a special token ID by exact text.
    pub fn id_of(&self, token: &str) -> Option<u32> {
        self.str_to_id.get(token).copied()
    }

    /// Lookup a special token text by token ID.
    pub fn str_of(&self, id: u32) -> Option<&str> {
        self.id_to_str.get(&id).map(|s| s.as_str())
    }

    /// Whether `id` is a registered special token.
    pub fn is_special(&self, id: u32) -> bool {
        self.id_to_str.contains_key(&id)
    }

    /// Default generation stop token IDs (`<|im_end|>`, `<|endoftext|>`).
    pub fn default_stop_token_ids(&self) -> Vec<u32> {
        if self.im_end == self.endoftext {
            vec![self.im_end]
        } else {
            vec![self.im_end, self.endoftext]
        }
    }

    /// Whether `id` terminates assistant generation.
    pub fn is_stop_token(&self, id: u32) -> bool {
        id == self.im_end || id == self.endoftext
    }

    /// Sorted list of `(token_str, id)` ordered longest-first for unambiguous matching.
    pub fn sorted_tokens_longest_first(&self) -> Vec<(String, u32)> {
        let mut items: Vec<(String, u32)> = self
            .str_to_id
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        items.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        items
    }
}
