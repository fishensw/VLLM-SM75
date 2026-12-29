use super::Sm75Tokenizer;

/// Incremental UTF-8 safe token-to-string decoder.
///
/// Buffers incomplete multi-byte UTF-8 sequences across BPE token boundaries so CJK
/// characters and emojis never produce premature replacement characters (`U+FFFD`).
pub struct IncrementalTokenDecoder<'a> {
    pub(super) tokenizer: &'a Sm75Tokenizer,
    pub(super) skip_special_tokens: bool,
    pub(super) pending_bytes: Vec<u8>,
}

impl<'a> IncrementalTokenDecoder<'a> {
    pub fn push_tokens(&mut self, ids: &[u32]) -> String {
        let mut out = String::new();
        for &id in ids {
            self.push_single(id, &mut out);
        }
        out
    }

    pub fn push_token(&mut self, id: u32) -> String {
        let mut out = String::new();
        self.push_single(id, &mut out);
        out
    }

    fn push_single(&mut self, id: u32, out: &mut String) {
        if let Some(sp) = self.tokenizer.special.str_of(id) {
            self.flush_lossy_into(out);
            if !self.skip_special_tokens
                || self.tokenizer.non_special_added_ids.contains(&id)
            {
                out.push_str(sp);
            }
            return;
        }
        if let Some(bytes) = self.tokenizer.token_bytes(id) {
            self.pending_bytes.extend_from_slice(&bytes);
            self.drain_valid_utf8(out);
        }
    }

    fn drain_valid_utf8(&mut self, out: &mut String) {
        loop {
            match std::str::from_utf8(&self.pending_bytes) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending_bytes.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        // Safety: `from_utf8` guarantees `..valid_up_to` is valid UTF-8.
                        let prefix = std::str::from_utf8(&self.pending_bytes[..valid_up_to])
                            .expect("valid UTF-8 prefix");
                        out.push_str(prefix);
                        self.pending_bytes.drain(..valid_up_to);
                    }
                    match err.error_len() {
                        Some(invalid_len) => {
                            out.push('\u{FFFD}');
                            self.pending_bytes.drain(..invalid_len);
                        }
                        None => {
                            // Incomplete trailing sequence — keep buffered for the next token.
                            break;
                        }
                    }
                }
            }
        }
    }

    fn flush_lossy_into(&mut self, out: &mut String) {
        if !self.pending_bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&self.pending_bytes));
            self.pending_bytes.clear();
        }
    }

    /// Flush any remaining buffered bytes at end-of-stream.
    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        self.flush_lossy_into(&mut out);
        out
    }
}

