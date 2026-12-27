use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Special token registry for Qwen4-35B-A3B, Qwen3.8-27B, and Muse-Glimmer-1.5-30B tokenizers.
///
/// Defaults match Qwen3 / Qwen3.8 / Qwen4 checkpoints (or Muse-Glimmer via
/// [`SpecialTokens::muse_glimmer_default`]) and are automatically updated from
/// `added_tokens` when loading a HuggingFace `tokenizer.json`.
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
    /// Optional Muse-Glimmer BOS token ID (preset: `200000`).
    #[serde(default)]
    pub bos: Option<u32>,
    /// Optional Muse-Glimmer `<|eot|>` end-of-turn stop token ID (preset: `200001`).
    #[serde(default)]
    pub eot: Option<u32>,
    /// Optional Muse-Glimmer `<|end_of_text|>` ATEM dual-EOS stop token ID (preset: `200008`).
    #[serde(default)]
    pub atem_eot: Option<u32>,
    /// Optional Muse-Glimmer pad token ID (preset: `200018`).
    #[serde(default)]
    pub pad: Option<u32>,
    /// Optional Muse-Glimmer `<|start|>` framing token ID.
    #[serde(default)]
    pub msg_start: Option<u32>,
    /// Optional Muse-Glimmer `<|message|>` framing token ID.
    #[serde(default)]
    pub msg_sep: Option<u32>,
    /// Optional Muse-Glimmer `<|eom|>` end-of-message framing token ID.
    #[serde(default)]
    pub eom: Option<u32>,
    /// Optional Muse-Glimmer `<|image_start|>` image delimiter token ID (preset: `200080`).
    #[serde(default)]
    pub image_start: Option<u32>,
    /// Optional Muse-Glimmer `<|image_end|>` image delimiter token ID (preset: `200081`).
    #[serde(default)]
    pub image_end: Option<u32>,
    /// Optional Muse-Glimmer `<|patch|>` image placeholder token ID (preset: `200092`).
    #[serde(default)]
    pub image_patch: Option<u32>,
    /// Optional Muse-Glimmer `<|video|>` video placeholder token ID (preset: `200091`).
    #[serde(default)]
    pub video_token: Option<u32>,
    /// Optional Muse-Glimmer DFlash mask token ID (preset: `201818`).
    #[serde(default)]
    pub dflash_mask: Option<u32>,
    /// Optional `<|audio_start|>` audio delimiter token ID (future Omni checkpoints).
    #[serde(default)]
    pub audio_start: Option<u32>,
    /// Optional `<|audio_end|>` audio delimiter token ID (future Omni checkpoints).
    #[serde(default)]
    pub audio_end: Option<u32>,
    /// Optional `<|audio_pad|>` audio placeholder token ID (future Omni checkpoints).
    #[serde(default)]
    pub audio_pad: Option<u32>,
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
pub const TOK_AUDIO_START: &str = "<|audio_start|>";
pub const TOK_AUDIO_END: &str = "<|audio_end|>";
pub const TOK_AUDIO_PAD: &str = "<|audio_pad|>";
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

// Muse-Glimmer-1.5-30B ATEM framing & multimodal special tokens.
pub const TOK_MUSE_BOS: &str = "<|begin_of_text|>";
pub const TOK_MUSE_EOT: &str = "<|eot|>";
pub const TOK_MUSE_EOM: &str = "<|eom|>";
pub const TOK_MUSE_ATEM_EOT: &str = "<|end_of_text|>";
pub const TOK_MUSE_PAD: &str = "<|pad|>";
pub const TOK_MUSE_START: &str = "<|start|>";
pub const TOK_MUSE_MESSAGE: &str = "<|message|>";
pub const TOK_MUSE_VIDEO: &str = "<|video|>";
pub const TOK_MUSE_IMAGE_START: &str = "<|image_start|>";
pub const TOK_MUSE_IMAGE_END: &str = "<|image_end|>";
pub const TOK_MUSE_IMAGE: &str = "<|patch|>";
pub const TOK_MUSE_DFLASH_MASK: &str = "<|dflash_mask|>";

pub const MUSE_BOS_ID: u32 = 200_000;
pub const MUSE_EOT_ID: u32 = 200_001;
pub const MUSE_ATEM_EOT_ID: u32 = 200_008;
pub const MUSE_PAD_ID: u32 = 200_018;
pub const MUSE_IMAGE_START_ID: u32 = 200_080;
pub const MUSE_IMAGE_END_ID: u32 = 200_081;
pub const MUSE_VIDEO_ID: u32 = 200_091;
pub const MUSE_IMAGE_ID: u32 = 200_092;
pub const MUSE_DFLASH_MASK_ID: u32 = 201_818;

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
            bos: None,
            eot: None,
            atem_eot: None,
            pad: None,
            msg_start: None,
            msg_sep: None,
            eom: None,
            image_start: None,
            image_end: None,
            image_patch: None,
            video_token: None,
            dflash_mask: None,
            audio_start: None,
            audio_end: None,
            audio_pad: None,
            str_to_id: HashMap::new(),
            id_to_str: HashMap::new(),
        };
        s.rebuild_tables();
        s
    }

    /// Built-in Muse-Glimmer-1.5-30B special token registry preset.
    ///
    /// Registers the known checkpoint token IDs (`bos=200000`, `eot=200001`,
    /// `atem_eot=200008`, `pad=200018`, `image_start=200080`, `image_end=200081`,
    /// `video=200091`, `image=200092`, `dflash_mask=201818`). Text framing tokens
    /// `<|start|>`, `<|message|>`, and `<|eom|>` are loaded dynamically from
    /// `tokenizer.json` `added_tokens` when present as special/added tokens.
    pub fn muse_glimmer_default() -> Self {
        let mut s = Self {
            endoftext: MUSE_ATEM_EOT_ID,
            im_start: 0,
            im_end: MUSE_EOT_ID,
            vision_start: MUSE_IMAGE_START_ID,
            vision_end: MUSE_IMAGE_END_ID,
            image_pad: MUSE_IMAGE_ID,
            video_pad: MUSE_VIDEO_ID,
            tool_call_start: 0,
            tool_call_end: 0,
            tool_response_start: 0,
            tool_response_end: 0,
            think_start: 0,
            think_end: 0,
            mask: MUSE_DFLASH_MASK_ID,
            fim_prefix: 0,
            fim_middle: 0,
            fim_suffix: 0,
            bos: Some(MUSE_BOS_ID),
            eot: Some(MUSE_EOT_ID),
            atem_eot: Some(MUSE_ATEM_EOT_ID),
            pad: Some(MUSE_PAD_ID),
            msg_start: None,
            msg_sep: None,
            eom: None,
            image_start: Some(MUSE_IMAGE_START_ID),
            image_end: Some(MUSE_IMAGE_END_ID),
            image_patch: Some(MUSE_IMAGE_ID),
            video_token: Some(MUSE_VIDEO_ID),
            dflash_mask: Some(MUSE_DFLASH_MASK_ID),
            audio_start: None,
            audio_end: None,
            audio_pad: None,
            str_to_id: HashMap::new(),
            id_to_str: HashMap::new(),
        };
        let defaults = [
            (TOK_MUSE_BOS, MUSE_BOS_ID),
            (TOK_MUSE_EOT, MUSE_EOT_ID),
            (TOK_MUSE_ATEM_EOT, MUSE_ATEM_EOT_ID),
            (TOK_MUSE_PAD, MUSE_PAD_ID),
            (TOK_MUSE_IMAGE_START, MUSE_IMAGE_START_ID),
            (TOK_MUSE_IMAGE_END, MUSE_IMAGE_END_ID),
            (TOK_MUSE_VIDEO, MUSE_VIDEO_ID),
            (TOK_MUSE_IMAGE, MUSE_IMAGE_ID),
            (TOK_MUSE_DFLASH_MASK, MUSE_DFLASH_MASK_ID),
        ];
        for (tok, id) in defaults {
            s.str_to_id.insert(tok.to_string(), id);
            s.id_to_str.insert(id, tok.to_string());
        }
        s
    }

    /// Whether this token registry tracks Muse-Glimmer ATEM dual-EOS stop tokens.
    pub fn is_muse_glimmer(&self) -> bool {
        self.eot.is_some() || self.atem_eot.is_some()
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
        self.bos = None;
        self.eot = None;
        self.atem_eot = None;
        self.pad = None;
        self.msg_start = None;
        self.msg_sep = None;
        self.eom = None;
        self.image_start = None;
        self.image_end = None;
        self.image_patch = None;
        self.video_token = None;
        self.dflash_mask = None;
        self.audio_start = None;
        self.audio_end = None;
        self.audio_pad = None;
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
            TOK_AUDIO_START => self.audio_start = Some(id),
            TOK_AUDIO_END => self.audio_end = Some(id),
            TOK_AUDIO_PAD => self.audio_pad = Some(id),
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
            TOK_MUSE_BOS | "<|bos|>" => self.bos = Some(id),
            TOK_MUSE_EOT | "<|eot_id|>" => {
                self.eot = Some(id);
                self.im_end = id;
            }
            TOK_MUSE_ATEM_EOT | "<|atem_eot|>" | "<|end_of_turn|>" => {
                self.atem_eot = Some(id);
                self.endoftext = id;
            }
            TOK_MUSE_PAD | "<|finetune_right_pad|>" | "<|finetune_right_pad_id|>" => {
                self.pad = Some(id)
            }
            TOK_MUSE_START => self.msg_start = Some(id),
            TOK_MUSE_MESSAGE => self.msg_sep = Some(id),
            TOK_MUSE_EOM | "<|eom_id|>" => self.eom = Some(id),
            TOK_MUSE_IMAGE_START => {
                self.image_start = Some(id);
                self.vision_start = id;
            }
            TOK_MUSE_IMAGE_END => {
                self.image_end = Some(id);
                self.vision_end = id;
            }
            TOK_MUSE_IMAGE => {
                self.image_patch = Some(id);
                self.image_pad = id;
            }
            TOK_MUSE_VIDEO => {
                self.video_token = Some(id);
                self.video_pad = id;
            }
            TOK_MUSE_DFLASH_MASK => {
                self.dflash_mask = Some(id);
                self.mask = id;
            }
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

    /// Default generation stop token IDs.
    ///
    /// - Qwen4 / Qwen3.8: `[<|im_end|>, <|endoftext|>]`
    /// - Muse-Glimmer: `[<|eot|> (200001), <|end_of_text|> (200008)]`
    pub fn default_stop_token_ids(&self) -> Vec<u32> {
        if self.is_muse_glimmer() {
            let mut ids = Vec::with_capacity(2);
            if let Some(id) = self.eot {
                ids.push(id);
            }
            if let Some(id) = self.atem_eot {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            return ids;
        }
        if self.im_end == self.endoftext {
            vec![self.im_end]
        } else {
            vec![self.im_end, self.endoftext]
        }
    }

    /// Alias for [`Self::default_stop_token_ids`].
    pub fn stop_token_ids(&self) -> Vec<u32> {
        self.default_stop_token_ids()
    }

    /// Whether `id` terminates assistant generation.
    pub fn is_stop_token(&self, id: u32) -> bool {
        if self.is_muse_glimmer() {
            return self.eot == Some(id) || self.atem_eot == Some(id);
        }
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
