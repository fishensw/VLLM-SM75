//! Thread-safe in-memory ephemeral store for OpenAI `/v1/responses` state.
//!
//! Enforces hard resource caps (`512` entries, `16 MiB` approximate payload + turn history,
//! `30 min` TTL) with deterministic LRU eviction on entry/byte pressure and automatic TTL expiry.
//! Requests specifying `store: false` never touch this store.

use serde_json::Value;
use sm75_tokenizer::{ChatMessage, ContentPart};
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Hard default maximum number of stored responses.
pub const DEFAULT_MAX_RESPONSES_ENTRIES: usize = 512;

/// Hard default maximum aggregate memory budget for stored responses (16 MiB).
pub const DEFAULT_MAX_RESPONSES_BYTES: usize = 16 * 1024 * 1024;

/// Hard default retention window for stored responses (30 minutes).
pub const DEFAULT_RESPONSES_TTL_SECS: u64 = 30 * 60;

/// Snapshot of a persisted response object and its sanitized conversation turns.
#[derive(Debug, Clone)]
pub struct StoredResponse {
    pub response: Value,
    pub turns: Vec<ChatMessage>,
    pub approx_bytes: usize,
    created_at: Instant,
    lru_seq: u64,
}

#[derive(Debug)]
struct StoreInner {
    entries: HashMap<String, StoredResponse>,
    total_bytes: usize,
    next_seq: u64,
    max_entries: usize,
    max_bytes: usize,
    ttl: Duration,
}

impl StoreInner {
    fn new(max_entries: usize, max_bytes: usize, ttl: Duration) -> Self {
        Self {
            entries: HashMap::new(),
            total_bytes: 0,
            next_seq: 1,
            max_entries,
            max_bytes,
            ttl,
        }
    }

    fn alloc_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        seq
    }

    fn purge_expired(&mut self, now: Instant) {
        let ttl = self.ttl;
        let expired_keys: Vec<String> = self
            .entries
            .iter()
            .filter(|(_, entry)| now.saturating_duration_since(entry.created_at) >= ttl)
            .map(|(k, _)| k.clone())
            .collect();
        for key in expired_keys {
            if let Some(removed) = self.entries.remove(&key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.approx_bytes);
            }
        }
    }

    fn evict_lru_one(&mut self) -> bool {
        let victim = self
            .entries
            .iter()
            .min_by_key(|(_, entry)| entry.lru_seq)
            .map(|(k, _)| k.clone());
        let Some(key) = victim else {
            return false;
        };
        if let Some(removed) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(removed.approx_bytes);
            true
        } else {
            false
        }
    }
}

/// Replace `ContentPart::Image` placeholders with lightweight text markers before saving
/// conversation history so subsequent `previous_response_id` turns never emit orphan
/// `<|image_pad|>` tokens without matching image tensors.
pub(crate) fn sanitize_turns_for_storage(turns: &[ChatMessage]) -> Vec<ChatMessage> {
    turns
        .iter()
        .map(|msg| {
            let content = msg
                .content
                .iter()
                .map(|part| match part {
                    ContentPart::Text(t) => ContentPart::Text(t.clone()),
                    ContentPart::Image { .. } => ContentPart::Text("[image]".to_string()),
                    ContentPart::Video { .. } => ContentPart::Text("[video]".to_string()),
                    ContentPart::Audio { .. } => ContentPart::Text("[audio]".to_string()),
                })
                .collect();
            ChatMessage {
                role: msg.role.clone(),
                content,
                reasoning_content: msg.reasoning_content.clone(),
                tool_calls: msg.tool_calls.clone(),
                tool_call_id: msg.tool_call_id.clone(),
                name: msg.name.clone(),
            }
        })
        .collect()
}

/// Compute a conservative approximate heap byte footprint for a response + turn history.
pub(crate) fn estimate_stored_bytes(response: &Value, turns: &[ChatMessage]) -> usize {
    let mut bytes = 64usize;
    bytes = bytes.saturating_add(
        serde_json::to_string(response)
            .map(|s| s.len())
            .unwrap_or(0),
    );
    for msg in turns {
        bytes = bytes.saturating_add(32 + msg.role.len());
        if let Some(rc) = &msg.reasoning_content {
            bytes = bytes.saturating_add(rc.len());
        }
        if let Some(id) = &msg.tool_call_id {
            bytes = bytes.saturating_add(id.len());
        }
        if let Some(name) = &msg.name {
            bytes = bytes.saturating_add(name.len());
        }
        for part in &msg.content {
            match part {
                ContentPart::Text(t) => bytes = bytes.saturating_add(t.len()),
                ContentPart::Image { .. }
                | ContentPart::Video { .. }
                | ContentPart::Audio { .. } => bytes = bytes.saturating_add(8),
            }
        }
        for tc in &msg.tool_calls {
            bytes = bytes.saturating_add(24 + tc.name.len());
            if let Some(id) = &tc.id {
                bytes = bytes.saturating_add(id.len());
            }
            bytes = bytes.saturating_add(
                serde_json::to_string(&tc.arguments)
                    .map(|s| s.len())
                    .unwrap_or(0),
            );
        }
    }
    bytes
}

/// Thread-safe bounded LRU+TTL in-memory store backing `/v1/responses`.
#[derive(Debug)]
pub struct ResponsesStore {
    inner: Mutex<StoreInner>,
}

impl Default for ResponsesStore {
    fn default() -> Self {
        Self::new()
    }
}

impl ResponsesStore {
    /// Construct a store with default production limits (`512` entries, `16 MiB`, `30 min`).
    pub fn new() -> Self {
        Self::with_limits(
            DEFAULT_MAX_RESPONSES_ENTRIES,
            DEFAULT_MAX_RESPONSES_BYTES,
            Duration::from_secs(DEFAULT_RESPONSES_TTL_SECS),
        )
    }

    /// Construct a store with explicit entry, byte, and TTL caps.
    pub fn with_limits(max_entries: usize, max_bytes: usize, ttl: Duration) -> Self {
        Self {
            inner: Mutex::new(StoreInner::new(max_entries, max_bytes, ttl)),
        }
    }

    fn lock_inner(&self) -> std::sync::MutexGuard<'_, StoreInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Persist a response and its turn history.
    ///
    /// Returns `false` (leaving existing entries intact) if the entry alone exceeds
    /// `max_bytes` or if `max_entries == 0` / `ttl` is zero.
    pub fn insert(&self, id: String, response: Value, turns: Vec<ChatMessage>) -> bool {
        let now = Instant::now();
        let sanitized_turns = sanitize_turns_for_storage(&turns);
        let approx_bytes = estimate_stored_bytes(&response, &sanitized_turns);

        let mut guard = self.lock_inner();
        guard.purge_expired(now);

        if guard.max_entries == 0 || guard.ttl.is_zero() || approx_bytes > guard.max_bytes {
            return false;
        }

        if let Some(prev) = guard.entries.remove(&id) {
            guard.total_bytes = guard.total_bytes.saturating_sub(prev.approx_bytes);
        }

        while guard.entries.len() >= guard.max_entries
            || guard.total_bytes.saturating_add(approx_bytes) > guard.max_bytes
        {
            if !guard.evict_lru_one() {
                break;
            }
        }

        if guard.entries.len() >= guard.max_entries
            || guard.total_bytes.saturating_add(approx_bytes) > guard.max_bytes
        {
            return false;
        }

        let lru_seq = guard.alloc_seq();
        guard.total_bytes = guard.total_bytes.saturating_add(approx_bytes);
        guard.entries.insert(
            id,
            StoredResponse {
                response,
                turns: sanitized_turns,
                approx_bytes,
                created_at: now,
                lru_seq,
            },
        );
        true
    }

    /// Retrieve a stored response JSON object and refresh its LRU position.
    pub fn get(&self, id: &str) -> Option<Value> {
        let now = Instant::now();
        let mut guard = self.lock_inner();
        guard.purge_expired(now);
        let next_seq = guard.alloc_seq();
        let entry = guard.entries.get_mut(id)?;
        entry.lru_seq = next_seq;
        Some(entry.response.clone())
    }

    /// Retrieve sanitized conversation turns for `previous_response_id` continuation
    /// and refresh the entry's LRU position.
    pub fn get_history(&self, id: &str) -> Option<Vec<ChatMessage>> {
        let now = Instant::now();
        let mut guard = self.lock_inner();
        guard.purge_expired(now);
        let next_seq = guard.alloc_seq();
        let entry = guard.entries.get_mut(id)?;
        entry.lru_seq = next_seq;
        Some(entry.turns.clone())
    }

    /// Delete a stored response by ID, returning `true` if a live entry was removed.
    pub fn delete(&self, id: &str) -> bool {
        let now = Instant::now();
        let mut guard = self.lock_inner();
        guard.purge_expired(now);
        if let Some(removed) = guard.entries.remove(id) {
            guard.total_bytes = guard.total_bytes.saturating_sub(removed.approx_bytes);
            true
        } else {
            false
        }
    }

    /// Return the current count of live (non-expired) entries.
    pub fn len(&self) -> usize {
        let now = Instant::now();
        let mut guard = self.lock_inner();
        guard.purge_expired(now);
        guard.entries.len()
    }

    /// Return `true` when there are no live entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return the approximate byte total across all live entries.
    pub fn total_bytes(&self) -> usize {
        let now = Instant::now();
        let mut guard = self.lock_inner();
        guard.purge_expired(now);
        guard.total_bytes
    }

    /// Configured hard maximum entry count.
    pub fn max_entries(&self) -> usize {
        self.lock_inner().max_entries
    }

    /// Configured hard maximum byte budget.
    pub fn max_bytes(&self) -> usize {
        self.lock_inner().max_bytes
    }

    /// Configured entry TTL duration.
    pub fn ttl(&self) -> Duration {
        self.lock_inner().ttl
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn defaults_match_hard_limits() {
        let store = ResponsesStore::new();
        assert_eq!(store.max_entries(), 512);
        assert_eq!(store.max_bytes(), 16 * 1024 * 1024);
        assert_eq!(store.ttl(), Duration::from_secs(30 * 60));
        assert!(store.is_empty());
        assert_eq!(store.total_bytes(), 0);
    }

    #[test]
    fn lru_eviction_by_entry_cap_and_get_refresh() {
        let store = ResponsesStore::with_limits(2, 1024 * 1024, Duration::from_secs(60));
        assert!(store.insert("r1".to_string(), json!({"id": "r1"}), vec![ChatMessage::user("a")]));
        assert!(store.insert("r2".to_string(), json!({"id": "r2"}), vec![ChatMessage::user("b")]));
        // Touch r1 so r2 becomes least-recently-used.
        assert!(store.get("r1").is_some());
        assert!(store.insert("r3".to_string(), json!({"id": "r3"}), vec![ChatMessage::user("c")]));

        assert_eq!(store.len(), 2);
        assert!(store.get("r1").is_some());
        assert!(store.get("r2").is_none());
        assert!(store.get("r3").is_some());
    }

    #[test]
    fn byte_cap_evicts_oldest_and_rejects_oversized_without_wiping() {
        let small = json!({"id": "s", "text": "x".repeat(120)});
        let entry_bytes = estimate_stored_bytes(&small, &[ChatMessage::user("hi")]);
        let store = ResponsesStore::with_limits(16, entry_bytes * 2 + 16, Duration::from_secs(60));

        assert!(store.insert("a".to_string(), small.clone(), vec![ChatMessage::user("hi")]));
        assert!(store.insert("b".to_string(), small.clone(), vec![ChatMessage::user("hi")]));
        assert_eq!(store.len(), 2);
        assert!(store.total_bytes() <= store.max_bytes());

        // Third entry of same size evicts "a".
        assert!(store.insert("c".to_string(), small, vec![ChatMessage::user("hi")]));
        assert!(store.get("a").is_none());
        assert!(store.get("b").is_some());
        assert!(store.get("c").is_some());

        // Oversized single entry is refused without deleting live entries.
        let huge = json!({"id": "huge", "text": "z".repeat(entry_bytes * 4)});
        assert!(!store.insert("huge".to_string(), huge, Vec::new()));
        assert_eq!(store.len(), 2);
        assert!(store.get("b").is_some());
        assert!(store.get("c").is_some());
    }

    #[test]
    fn ttl_expiry_and_delete_free_bytes_and_strip_images() {
        let store = ResponsesStore::with_limits(8, 1024 * 1024, Duration::from_millis(25));
        let img_turn = ChatMessage::user_parts(vec![
            ContentPart::Text("describe".to_string()),
            ContentPart::Image { num_visual_tokens: 64 },
            ContentPart::Video {
                frame_tokens: vec![(0.5, 32), (1.5, 32)],
            },
            ContentPart::Audio { num_audio_tokens: 16 },
        ]);
        assert!(store.insert("img".to_string(), json!({"id": "img"}), vec![img_turn]));
        let hist = store.get_history("img").unwrap();
        assert_eq!(hist[0].image_count(), 0);
        assert_eq!(hist[0].plain_text(), "describe[image][video][audio]");

        assert!(store.delete("img"));
        assert!(!store.delete("img"));
        assert_eq!(store.total_bytes(), 0);

        assert!(store.insert("exp".to_string(), json!({"id": "exp"}), Vec::new()));
        assert_eq!(store.len(), 1);
        std::thread::sleep(Duration::from_millis(40));
        assert_eq!(store.len(), 0);
        assert_eq!(store.total_bytes(), 0);
        assert!(store.get("exp").is_none());
    }
}
