use crate::special::{
    SpecialTokens, TOK_ENDOFTEXT, TOK_FIM_MIDDLE, TOK_FIM_PREFIX, TOK_FIM_SUFFIX, TOK_IMAGE_PAD,
    TOK_IM_END, TOK_IM_START, TOK_MASK, TOK_MUSE_ATEM_EOT, TOK_MUSE_BOS, TOK_MUSE_DFLASH_MASK,
    TOK_MUSE_EOM, TOK_MUSE_EOT, TOK_MUSE_IMAGE, TOK_MUSE_IMAGE_END, TOK_MUSE_IMAGE_START,
    TOK_MUSE_MESSAGE, TOK_MUSE_PAD, TOK_MUSE_START,
    TOK_MUSE_VIDEO, TOK_THINK_END, TOK_THINK_START, TOK_TOOL_CALL_END, TOK_TOOL_CALL_START,
    TOK_TOOL_RESPONSE_END, TOK_TOOL_RESPONSE_START, TOK_VIDEO_PAD, TOK_VISION_END,
    TOK_VISION_START,
};
use ahash::AHashMap;
use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD};
use base64::Engine as _;
use serde::Deserialize;
use sm75_core::{Result, Sm75Error};
use std::collections::{HashMap, HashSet};
use std::path::Path;


mod pretokenize;
mod streaming;

pub use pretokenize::pretokenize_qwen;
#[cfg(test)]
use pretokenize::is_qwen_letter;
pub use streaming::IncrementalTokenDecoder;

fn is_known_qwen_control_token(token: &str) -> bool {
    matches!(
        token,
        TOK_ENDOFTEXT
            | TOK_IM_START
            | TOK_IM_END
            | TOK_VISION_START
            | TOK_VISION_END
            | TOK_IMAGE_PAD
            | TOK_VIDEO_PAD
            | TOK_TOOL_CALL_START
            | TOK_TOOL_CALL_END
            | TOK_TOOL_RESPONSE_START
            | TOK_TOOL_RESPONSE_END
            | TOK_THINK_START
            | TOK_THINK_END
            | TOK_MASK
            | TOK_FIM_PREFIX
            | TOK_FIM_MIDDLE
            | TOK_FIM_SUFFIX
    )
}

fn is_known_muse_control_token(token: &str) -> bool {
    matches!(
        token,
        TOK_MUSE_BOS
            | "<|bos|>"
            | TOK_MUSE_EOT
            | "<|eot_id|>"
            | TOK_MUSE_ATEM_EOT
            | "<|atem_eot|>"
            | "<|end_of_turn|>"
            | TOK_MUSE_PAD
            | "<|finetune_right_pad|>"
            | "<|finetune_right_pad_id|>"
            | TOK_MUSE_START
            | TOK_MUSE_MESSAGE
            | TOK_MUSE_EOM
            | "<|eom_id|>"
            | TOK_MUSE_IMAGE_START
            | TOK_MUSE_IMAGE_END
            | TOK_MUSE_IMAGE
            | TOK_MUSE_VIDEO
            | TOK_MUSE_DFLASH_MASK
    )
}

/// Decode RFC 4648 base64 (ignoring ASCII whitespace, tolerant of missing `=` padding).
pub fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let cleaned: String = input
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    STANDARD
        .decode(cleaned.as_bytes())
        .or_else(|_| STANDARD_NO_PAD.decode(cleaned.as_bytes()))
        .map_err(|e| Sm75Error::Tokenizer(format!("invalid base64 payload: {e}")))
}

/// Standard GPT-2 / HuggingFace ByteLevel bijective byte -> Unicode char mapping.
pub fn bytes_to_unicode_table() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut direct = [false; 256];
    for b in 33u16..=126 {
        direct[b as usize] = true;
    }
    for b in 161u16..=172 {
        direct[b as usize] = true;
    }
    for b in 174u16..=255 {
        direct[b as usize] = true;
    }
    let mut n = 0u32;
    for b in 0u16..=255 {
        if direct[b as usize] {
            table[b as usize] = char::from_u32(b as u32).unwrap();
        } else {
            table[b as usize] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    table
}

fn unicode_to_bytes_map() -> AHashMap<char, u8> {
    let table = bytes_to_unicode_table();
    let mut map = AHashMap::with_capacity(256);
    for (b, &ch) in table.iter().enumerate() {
        map.insert(ch, b as u8);
    }
    map
}

fn decode_bytelevel_piece(piece: &str, u2b: &AHashMap<char, u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(piece.len());
    for ch in piece.chars() {
        if let Some(&b) = u2b.get(&ch) {
            out.push(b);
        } else {
            // Non-bytelevel fallback (e.g. direct Unicode vocab token).
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            out.extend_from_slice(s.as_bytes());
        }
    }
    out
}


const MAX_ENCODE_CHUNK_CACHE: usize = 8192;

#[inline]
fn write_merge_key(buf: &mut Vec<u8>, left: &[u8], right: &[u8]) {
    buf.clear();
    buf.reserve(8 + left.len() + right.len());
    buf.extend_from_slice(&(left.len() as u64).to_le_bytes());
    buf.extend_from_slice(left);
    buf.extend_from_slice(right);
}

#[derive(Debug, Clone)]
enum BpeBackend {
    /// HuggingFace `tokenizer.json` ByteLevel BPE (vocab + explicit merge ranks).
    HfByteLevel {
        vocab: AHashMap<Vec<u8>, u32>,
        id_to_bytes: AHashMap<u32, Vec<u8>>,
        merge_ranks: AHashMap<Vec<u8>, u32>,
        byte_fallback: [u32; 256],
    },
    /// Qwen `.tiktoken` base64 rank table (rank == token ID == merge priority).
    Tiktoken {
        encoder: AHashMap<Vec<u8>, u32>,
        decoder: AHashMap<u32, Vec<u8>>,
    },
    /// Deterministic byte-level fallback tokenizer for unit tests & mock mode without disk files.
    FallbackByte,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerFormat {
    HfTokenizerJson,
    Tiktoken,
    FallbackByte,
}

/// Pure-Rust Dual Tokenizer supporting HuggingFace `tokenizer.json`, Qwen `.tiktoken`,
/// and a lossless byte-level fallback for standalone testing.
#[derive(Debug, Clone)]
pub struct Sm75Tokenizer {
    backend: BpeBackend,
    special: SpecialTokens,
    /// IDs registered in `special` for atomic matching and `SpecialTokens` field tracking
    /// whose HuggingFace `added_tokens` entry has `"special": false` (so `skip_special_tokens=true`
    /// keeps them in decoded text, matching HF `tokenizers`).
    non_special_added_ids: HashSet<u32>,
    sorted_specials: Vec<(String, u32)>,
    vocab_size: usize,
    chat_template: Option<String>,
}

#[derive(Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    model: HfModel,
}

#[derive(Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
struct HfModel {
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<HfMergeEntry>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum HfMergeEntry {
    PairStr(String),
    PairVec(Vec<String>),
}

impl Default for Sm75Tokenizer {
    fn default() -> Self {
        Self::fallback_byte()
    }
}

impl Sm75Tokenizer {
    /// Build a deterministic byte-level fallback tokenizer (IDs `0..=255` = raw bytes + Qwen4 special tokens).
    pub fn fallback_byte() -> Self {
        let special = SpecialTokens::qwen4_default();
        let sorted_specials = special.sorted_tokens_longest_first();
        Self {
            backend: BpeBackend::FallbackByte,
            special,
            non_special_added_ids: HashSet::new(),
            sorted_specials,
            vocab_size: crate::QWEN4_VOCAB_SIZE,
            chat_template: None,
        }
    }

    /// Build a deterministic byte-level fallback tokenizer with Muse-Glimmer special tokens.
    pub fn fallback_muse() -> Self {
        let special = SpecialTokens::muse_glimmer_default();
        let sorted_specials = special.sorted_tokens_longest_first();
        Self {
            backend: BpeBackend::FallbackByte,
            special,
            non_special_added_ids: HashSet::new(),
            sorted_specials,
            vocab_size: crate::special::MUSE_DFLASH_MASK_ID as usize + 1,
            chat_template: None,
        }
    }

    /// Load a tokenizer automatically from a model directory.
    ///
    /// Search order:
    /// 1. `tokenizer.json` (HuggingFace ByteLevel BPE)
    /// 2. `tiktoken.model` (Qwen4 official tiktoken base64 rank table)
    /// 3. `qwen.tiktoken` or any `*.tiktoken` file
    /// 4. `tokenizer-compat/tokenizer.json` (Qwen4 HuggingFace compatibility fallback)
    /// Also reads `tokenizer_config.json` (`added_tokens_decoder` + `chat_template`) and
    /// `chat_template.jinja` if present.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let tok_json = dir.join("tokenizer.json");
        let tik_model = dir.join("tiktoken.model");
        let qwen_tik = dir.join("qwen.tiktoken");
        let compat_json = dir.join("tokenizer-compat").join("tokenizer.json");

        let mut tok = if tok_json.is_file() {
            Self::from_tokenizer_json(&tok_json)?
        } else if tik_model.is_file() {
            Self::from_tiktoken(&tik_model)?
        } else if qwen_tik.is_file() {
            Self::from_tiktoken(&qwen_tik)?
        } else {
            let mut found = None;
            if let Ok(rd) = std::fs::read_dir(dir) {
                for entry in rd.flatten() {
                    let p = entry.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("tiktoken") {
                        found = Some(p);
                        break;
                    }
                }
            }
            if let Some(p) = found {
                Self::from_tiktoken(&p)?
            } else if compat_json.is_file() {
                Self::from_tokenizer_json(&compat_json)?
            } else {
                return Err(Sm75Error::Tokenizer(format!(
                    "no tokenizer.json, tiktoken.model, *.tiktoken, or tokenizer-compat/tokenizer.json found in {}",
                    dir.display()
                )));
            }
        };

        // Apply authoritative added_tokens_decoder and optional chat_template from tokenizer_config.json.
        let cfg_path = dir.join("tokenizer_config.json");
        if cfg_path.is_file() {
            if let Ok(raw) = std::fs::read_to_string(&cfg_path) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                    if let Some(decoder_map) =
                        v.get("added_tokens_decoder").and_then(|x| x.as_object())
                    {
                        if !decoder_map.is_empty() {
                            let mut parsed_entries: Vec<(u32, String, bool)> =
                                Vec::with_capacity(decoder_map.len());
                            for (id_str, info) in decoder_map {
                                if let (Ok(id), Some(content)) = (
                                    id_str.parse::<u32>(),
                                    info.get("content").and_then(|c| c.as_str()),
                                ) {
                                    let is_special = info
                                        .get("special")
                                        .and_then(|s| s.as_bool())
                                        .unwrap_or(true);
                                    parsed_entries.push((id, content.to_string(), is_special));
                                }
                            }
                            if !parsed_entries.is_empty() {
                                parsed_entries.sort_by_key(|(id, _, _)| *id);
                                tok.special.clear_tables();
                                tok.non_special_added_ids.clear();
                                let mut max_added_id = 0u32;
                                for (id, content, is_special) in parsed_entries {
                                    max_added_id = max_added_id.max(id);
                                    tok.special.register(&content, id);
                                    if !is_special {
                                        tok.non_special_added_ids.insert(id);
                                    }
                                }
                                tok.sorted_specials = tok.special.sorted_tokens_longest_first();
                                tok.vocab_size = tok.vocab_size.max(max_added_id as usize + 1);
                            }
                        }
                    }
                    if let Some(tpl) = v.get("chat_template").and_then(|x| x.as_str()) {
                        if !tpl.trim().is_empty() {
                            tok.chat_template = Some(tpl.to_string());
                        }
                    }
                }
            }
        }

        // Prefer standalone chat_template.jinja if present (at root or tokenizer-compat).
        for jinja_path in [
            dir.join("chat_template.jinja"),
            dir.join("tokenizer-compat").join("chat_template.jinja"),
        ] {
            if jinja_path.is_file() {
                if let Ok(raw) = std::fs::read_to_string(&jinja_path) {
                    if !raw.trim().is_empty() {
                        tok.chat_template = Some(raw);
                        break;
                    }
                }
            }
        }

        Ok(tok)
    }

    /// Load HuggingFace `tokenizer.json` from a file path.
    pub fn from_tokenizer_json(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        Self::from_tokenizer_json_str(&raw)
    }

    /// Parse HuggingFace `tokenizer.json` content directly from a JSON string.
    pub fn from_tokenizer_json_str(json: &str) -> Result<Self> {
        let parsed: HfTokenizerJson = serde_json::from_str(json)
            .map_err(|e| Sm75Error::Tokenizer(format!("failed to parse tokenizer.json: {e}")))?;

        let u2b = unicode_to_bytes_map();
        let b2u = bytes_to_unicode_table();
        let mut vocab = AHashMap::with_capacity(parsed.model.vocab.len());
        let mut id_to_bytes = AHashMap::with_capacity(parsed.model.vocab.len());
        let mut max_id = 0u32;

        for (piece, id) in &parsed.model.vocab {
            let raw = decode_bytelevel_piece(piece, &u2b);
            vocab.insert(raw.clone(), *id);
            id_to_bytes.insert(*id, raw);
            max_id = max_id.max(*id);
        }

        let mut byte_fallback = [0u32; 256];
        for b in 0u16..=255 {
            let key = [b as u8];
            if let Some(&id) = vocab.get(key.as_slice()) {
                byte_fallback[b as usize] = id;
            } else {
                let ch_str = b2u[b as usize].to_string();
                if let Some(&id) = parsed.model.vocab.get(&ch_str) {
                    byte_fallback[b as usize] = id;
                } else {
                    byte_fallback[b as usize] = b as u32;
                }
            }
        }

        let mut merge_ranks = AHashMap::with_capacity(parsed.model.merges.len());
        for (rank, entry) in parsed.model.merges.into_iter().enumerate() {
            let pair = match entry {
                HfMergeEntry::PairStr(s) => {
                    s.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string()))
                }
                HfMergeEntry::PairVec(v) if v.len() == 2 => {
                    Some((v[0].clone(), v[1].clone()))
                }
                _ => None,
            };
            if let Some((left_s, right_s)) = pair {
                let left = decode_bytelevel_piece(&left_s, &u2b);
                let right = decode_bytelevel_piece(&right_s, &u2b);
                let mut key = Vec::with_capacity(8 + left.len() + right.len());
                write_merge_key(&mut key, &left, &right);
                merge_ranks.insert(key, rank as u32);
            }
        }

        let mut special = SpecialTokens::qwen4_default();
        let mut non_special_added_ids = HashSet::new();
        if parsed.added_tokens.iter().any(|t| t.special) {
            special.clear_tables();
        }
        for tok in parsed.added_tokens {
            max_id = max_id.max(tok.id);
            let is_ctrl = is_known_qwen_control_token(&tok.content)
                || is_known_muse_control_token(&tok.content);
            if tok.special || is_ctrl || special.id_of(&tok.content).is_some() {
                special.register(&tok.content, tok.id);
                if tok.special {
                    non_special_added_ids.remove(&tok.id);
                } else if is_ctrl {
                    non_special_added_ids.insert(tok.id);
                }
            } else {
                let raw = tok.content.as_bytes().to_vec();
                vocab.entry(raw.clone()).or_insert(tok.id);
                id_to_bytes.entry(tok.id).or_insert(raw);
            }
        }

        let sorted_specials = special.sorted_tokens_longest_first();
        let vocab_size = (max_id as usize + 1).max(vocab.len());

        Ok(Self {
            backend: BpeBackend::HfByteLevel {
                vocab,
                id_to_bytes,
                merge_ranks,
                byte_fallback,
            },
            special,
            non_special_added_ids,
            sorted_specials,
            vocab_size,
            chat_template: None,
        })
    }

    /// Load a Qwen `.tiktoken` base64 rank file from disk.
    pub fn from_tiktoken(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        Self::from_tiktoken_str(&raw)
    }

    /// Parse Qwen `.tiktoken` rank lines (`<base64> <rank>`).
    pub fn from_tiktoken_str(content: &str) -> Result<Self> {
        let mut encoder = AHashMap::new();
        let mut decoder = AHashMap::new();
        let mut max_id = 0u32;

        for (line_idx, raw_line) in content.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let b64 = parts.next().ok_or_else(|| {
                Sm75Error::Tokenizer(format!("tiktoken line {}: missing token", line_idx + 1))
            })?;
            let rank_str = parts.next().ok_or_else(|| {
                Sm75Error::Tokenizer(format!("tiktoken line {}: missing rank", line_idx + 1))
            })?;
            let rank: u32 = rank_str.parse().map_err(|e| {
                Sm75Error::Tokenizer(format!(
                    "tiktoken line {}: invalid rank '{}': {}",
                    line_idx + 1,
                    rank_str,
                    e
                ))
            })?;
            let bytes = decode_base64(b64)?;
            encoder.insert(bytes.clone(), rank);
            decoder.insert(rank, bytes);
            max_id = max_id.max(rank);
        }

        if encoder.is_empty() {
            return Err(Sm75Error::Tokenizer(
                "tiktoken file contained no vocabulary entries".to_string(),
            ));
        }

        let special = SpecialTokens::qwen4_default();
        let sorted_specials = special.sorted_tokens_longest_first();
        let vocab_size = (max_id as usize + 1).max(encoder.len());

        Ok(Self {
            backend: BpeBackend::Tiktoken { encoder, decoder },
            special,
            non_special_added_ids: HashSet::new(),
            sorted_specials,
            vocab_size,
            chat_template: None,
        })
    }

    pub fn format(&self) -> TokenizerFormat {
        match self.backend {
            BpeBackend::HfByteLevel { .. } => TokenizerFormat::HfTokenizerJson,
            BpeBackend::Tiktoken { .. } => TokenizerFormat::Tiktoken,
            BpeBackend::FallbackByte => TokenizerFormat::FallbackByte,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn special_tokens(&self) -> &SpecialTokens {
        &self.special
    }

    pub fn is_muse_glimmer(&self) -> bool {
        self.special.is_muse_glimmer()
    }

    pub fn stop_token_ids(&self) -> Vec<u32> {
        self.special.stop_token_ids()
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        self.special.is_stop_token(id)
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    pub fn with_chat_template(mut self, template: impl Into<String>) -> Self {
        self.chat_template = Some(template.into());
        self
    }

    /// Encode text strictly as ordinary BPE tokens — NEVER emitting special control token IDs.
    ///
    /// Guarantees user-supplied strings like `<think>` or `<|im_end|>` cannot hijack
    /// chat boundaries or reasoning markers.
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(text.len() / 2 + 1);
        if matches!(self.backend, BpeBackend::FallbackByte) {
            out.extend(text.as_bytes().iter().map(|&b| b as u32));
            return out;
        }
        let mut chunk_cache = AHashMap::new();
        let mut key_buf = Vec::new();
        self.encode_ordinary_into(text, &mut chunk_cache, &mut key_buf, &mut out);
        out
    }

    fn encode_ordinary_into<'a>(
        &self,
        text: &'a str,
        chunk_cache: &mut AHashMap<&'a str, Vec<u32>>,
        key_buf: &mut Vec<u8>,
        out: &mut Vec<u32>,
    ) {
        if text.is_empty() {
            return;
        }
        match &self.backend {
            BpeBackend::FallbackByte => {
                out.extend(text.as_bytes().iter().map(|&b| b as u32));
            }
            BpeBackend::HfByteLevel {
                vocab,
                merge_ranks,
                byte_fallback,
                ..
            } => {
                for chunk in pretokenize_qwen(text) {
                    let raw = chunk.as_bytes();
                    if let Some(&id) = vocab.get(raw) {
                        out.push(id);
                    } else if let Some(cached) = chunk_cache.get(chunk) {
                        out.extend_from_slice(cached);
                    } else {
                        let start = out.len();
                        self.bpe_hf_chunk(
                            raw,
                            vocab,
                            merge_ranks,
                            byte_fallback,
                            key_buf,
                            out,
                        );
                        if chunk_cache.len() < MAX_ENCODE_CHUNK_CACHE {
                            chunk_cache.insert(chunk, out[start..].to_vec());
                        }
                    }
                }
            }
            BpeBackend::Tiktoken { encoder, .. } => {
                for chunk in pretokenize_qwen(text) {
                    let raw = chunk.as_bytes();
                    if let Some(&id) = encoder.get(raw) {
                        out.push(id);
                    } else if let Some(cached) = chunk_cache.get(chunk) {
                        out.extend_from_slice(cached);
                    } else {
                        let start = out.len();
                        self.bpe_tiktoken_chunk(raw, encoder, out);
                        if chunk_cache.len() < MAX_ENCODE_CHUNK_CACHE {
                            chunk_cache.insert(chunk, out[start..].to_vec());
                        }
                    }
                }
            }
        }
    }

    /// Encode text, optionally recognizing registered special tokens when `allow_special == true`.
    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        if !allow_special || text.is_empty() {
            return self.encode_ordinary(text);
        }
        let mut out = Vec::with_capacity(text.len() / 2 + 4);
        let mut chunk_cache = AHashMap::new();
        let mut key_buf = Vec::new();
        let mut pos = 0;
        let bytes = text.as_bytes();
        let mut literal_start = 0;

        while pos < bytes.len() {
            // Fast skip: all Qwen special tokens start with '<'
            if bytes[pos] == b'<' {
                let rem = &text[pos..];
                let mut matched: Option<(usize, u32)> = None;
                for (tok_str, tok_id) in &self.sorted_specials {
                    if rem.starts_with(tok_str.as_str()) {
                        matched = Some((tok_str.len(), *tok_id));
                        break;
                    }
                }
                if let Some((tok_len, tok_id)) = matched {
                    if pos > literal_start {
                        self.encode_ordinary_into(
                            &text[literal_start..pos],
                            &mut chunk_cache,
                            &mut key_buf,
                            &mut out,
                        );
                    }
                    out.push(tok_id);
                    pos += tok_len;
                    literal_start = pos;
                    continue;
                }
            }
            let ch_len = text[pos..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            pos += ch_len;
        }
        if literal_start < bytes.len() {
            self.encode_ordinary_into(
                &text[literal_start..],
                &mut chunk_cache,
                &mut key_buf,
                &mut out,
            );
        }
        out
    }

    fn bpe_hf_chunk(
        &self,
        raw: &[u8],
        vocab: &AHashMap<Vec<u8>, u32>,
        merge_ranks: &AHashMap<Vec<u8>, u32>,
        byte_fallback: &[u32; 256],
        key_buf: &mut Vec<u8>,
        out: &mut Vec<u32>,
    ) {
        if raw.is_empty() {
            return;
        }
        let mut spans: Vec<(usize, usize)> = (0..raw.len()).map(|i| (i, i + 1)).collect();
        if spans.len() > 1 {
            let mut pair_ranks: Vec<u32> = Vec::with_capacity(spans.len() - 1);
            for i in 0..spans.len() - 1 {
                write_merge_key(
                    key_buf,
                    &raw[spans[i].0..spans[i].1],
                    &raw[spans[i + 1].0..spans[i + 1].1],
                );
                pair_ranks.push(
                    merge_ranks
                        .get(key_buf.as_slice())
                        .copied()
                        .unwrap_or(u32::MAX),
                );
            }
            while spans.len() > 1 {
                let mut best_idx = 0;
                let mut best_rank = u32::MAX;
                for (i, &rank) in pair_ranks.iter().enumerate() {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
                if best_rank == u32::MAX {
                    break;
                }
                spans[best_idx].1 = spans[best_idx + 1].1;
                spans.remove(best_idx + 1);
                pair_ranks.remove(best_idx);
                if best_idx > 0 {
                    write_merge_key(
                        key_buf,
                        &raw[spans[best_idx - 1].0..spans[best_idx - 1].1],
                        &raw[spans[best_idx].0..spans[best_idx].1],
                    );
                    pair_ranks[best_idx - 1] = merge_ranks
                        .get(key_buf.as_slice())
                        .copied()
                        .unwrap_or(u32::MAX);
                }
                if best_idx < pair_ranks.len() {
                    write_merge_key(
                        key_buf,
                        &raw[spans[best_idx].0..spans[best_idx].1],
                        &raw[spans[best_idx + 1].0..spans[best_idx + 1].1],
                    );
                    pair_ranks[best_idx] = merge_ranks
                        .get(key_buf.as_slice())
                        .copied()
                        .unwrap_or(u32::MAX);
                }
            }
        }
        for &(start, end) in &spans {
            let piece = &raw[start..end];
            if let Some(&id) = vocab.get(piece) {
                out.push(id);
            } else {
                for &b in piece {
                    out.push(byte_fallback[b as usize]);
                }
            }
        }
    }

    fn bpe_tiktoken_chunk(
        &self,
        raw: &[u8],
        encoder: &AHashMap<Vec<u8>, u32>,
        out: &mut Vec<u32>,
    ) {
        if raw.is_empty() {
            return;
        }
        let mut parts: Vec<Vec<u8>> = raw.iter().map(|&b| vec![b]).collect();
        let mut merged_buf = Vec::with_capacity(32);
        while parts.len() > 1 {
            let mut best_idx = None;
            let mut best_rank = u32::MAX;
            for i in 0..parts.len() - 1 {
                merged_buf.clear();
                merged_buf.extend_from_slice(&parts[i]);
                merged_buf.extend_from_slice(&parts[i + 1]);
                if let Some(&rank) = encoder.get(&merged_buf) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            match best_idx {
                Some(idx) => {
                    let right = parts.remove(idx + 1);
                    parts[idx].extend_from_slice(&right);
                }
                None => break,
            }
        }
        for piece in parts {
            if let Some(&id) = encoder.get(&piece) {
                out.push(id);
            } else {
                for b in piece {
                    if let Some(&id) = encoder.get([b].as_slice()) {
                        out.push(id);
                    } else {
                        out.push(b as u32);
                    }
                }
            }
        }
    }

    /// Resolve a single token ID into raw bytes (None if it is a special token or unknown).
    pub fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        if self.special.is_special(id) {
            return None;
        }
        match &self.backend {
            BpeBackend::FallbackByte => {
                if id <= 255 {
                    Some(vec![id as u8])
                } else {
                    None
                }
            }
            BpeBackend::HfByteLevel { id_to_bytes, .. } => id_to_bytes.get(&id).cloned(),
            BpeBackend::Tiktoken { decoder, .. } => decoder.get(&id).cloned(),
        }
    }

    /// Decode a sequence of token IDs into a UTF-8 string.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut out = String::new();
        let mut byte_buf = Vec::new();

        for &id in ids {
            if let Some(sp) = self.special.str_of(id) {
                if !byte_buf.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&byte_buf));
                    byte_buf.clear();
                }
                if !skip_special_tokens || self.non_special_added_ids.contains(&id) {
                    out.push_str(sp);
                }
                continue;
            }
            if let Some(bytes) = self.token_bytes(id) {
                byte_buf.extend_from_slice(&bytes);
            }
        }
        if !byte_buf.is_empty() {
            out.push_str(&String::from_utf8_lossy(&byte_buf));
        }
        out
    }

    /// Create a UTF-8 safe incremental streaming decoder for SSE generation.
    pub fn streaming_decoder(&self, skip_special_tokens: bool) -> IncrementalTokenDecoder<'_> {
        IncrementalTokenDecoder {
            tokenizer: self,
            skip_special_tokens,
            pending_bytes: Vec::new(),
        }
    }
}


#[cfg(test)]
mod tests;
