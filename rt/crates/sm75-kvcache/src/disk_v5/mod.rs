//! Native Rust L3 V5 `O_DIRECT` SSD Prefix Store (Contract C-103, FastLLM PR #802 layout).
//!
//! Layout under `<root>/v5/`:
//! - `LOCK` — exclusive non-blocking `flock(LOCK_EX | LOCK_NB)` (Unix)
//! - `FORMAT` — `"sm75-prefix-v5 1\n"`
//! - `meta/<sha256>.m` — atomic metadata blobs (`.tmp` + `fdatasync` + `rename` + `fsync(dir)`)
//! - `mm/<sha256>.mm` — atomic optional multimodal feature blobs
//! - `<identity_sha256>/<incarnation_hex16>.v5f` — append-only conversation file:
//!   - Dual 4 KiB ping-pong headers (`FLV5HDR1`, offset `0` and `4096`)
//!   - Dual ping-pong off-grid prompt-end slots (`slot_writing[2]` race guard)
//!   - Append-only 4 KiB-aligned uncompressed `FLV5CHK1` chunk logs (zero zstd on hot read path)
//!
//! Branching creates a child `.v5f` referencing `(parent_inc, parent_kv, parent_kv_digest)`
//! with zero prefix copy. D8 tail truncation (`trim_lru_tail`) respects `trim_floor` and
//! active `pin_extents`, writes the shrunk durable header first, then `ftruncate` + `fdatasync`
//! while preserving `mtime` via `futimens`.

use sha2::{Digest, Sha256};
use sm75_core::{Result, Sm75Error};
use std::time::{SystemTime, UNIX_EPOCH};

/// 4 KiB NVMe / `O_DIRECT` alignment unit.
pub const K_BLOCK: u64 = 4096;
/// Single ping-pong header size (4 KiB).
pub const K_HEADER_BYTES: u64 = 4096;
/// Offset where ping-pong slot 0 begins (`2 * K_HEADER_BYTES`).
pub const K_SLOT_BASE: u64 = 2 * K_HEADER_BYTES;
/// Header magic bytes.
pub const K_HEADER_MAGIC: [u8; 8] = *b"FLV5HDR1";
/// Chunk magic bytes.
pub const K_CHUNK_MAGIC: [u8; 8] = *b"FLV5CHK1";
/// On-disk format version.
pub const K_FORMAT_VERSION: u32 = 1;
/// Contents of `<root>/v5/FORMAT`.
pub const K_FORMAT_TEXT: &str = "sm75-prefix-v5 1\n";

const K_CHUNK_FIXED: usize = 64;
const K_ENTRY_BYTES: usize = 56;
const K_HEADER_CRC_OFF: usize = 240;
const K_TRIM_LEASE: u64 = u64::MAX;

/* ========================================================================= */
/* Hashing & small helpers                                                   */
/* ========================================================================= */

#[inline]
fn round_up_4k(value: u64) -> u64 {
    value
        .checked_add(K_BLOCK - 1)
        .map_or(u64::MAX & !(K_BLOCK - 1), |v| v & !(K_BLOCK - 1))
}

#[inline]
fn round_up_4k_usize(value: usize) -> Result<usize> {
    let mask = (K_BLOCK as usize) - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| Sm75Error::InvalidConfig(format!("4 KiB alignment overflow for {value}")))
}

#[inline]
fn wall_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64)
}

/// Compute lowercase 64-hex SHA-256 digest of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex::encode(hasher.finalize())
}

#[inline]
fn is_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn hex_to_raw(s: &str) -> Option<[u8; 32]> {
    if !is_digest(s) {
        return None;
    }
    let mut raw = [0u8; 32];
    hex::decode_to_slice(s, &mut raw).ok()?;
    Some(raw)
}

fn inc_filename(inc: u64) -> String {
    format!("{inc:016x}.v5f")
}

fn next_nonzero_inc(rng: &mut u64) -> u64 {
    // SplitMix64 seeded from wall clock + address entropy.
    let mut z = *rng;
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    *rng = z;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let out = z ^ (z >> 31);
    if out == 0 { 1 } else { out }
}

fn initial_rng_seed() -> u64 {
    let t = wall_ns();
    let p = std::process::id() as u64;
    let mut seed = t ^ p.rotate_left(17) ^ 0xA5A5_5A5A_1234_5678;
    let _ = next_nonzero_inc(&mut seed);
    seed
}

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn get_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn get_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

mod aligned;
mod crc;
mod format;
mod io_ops;
mod manifest;
mod state;
mod store;
mod stream;

pub use aligned::AlignedBuf;
pub use crc::{crc32c_hw, crc32c_soft};
pub use manifest::{
    BlobRef, DiskCheckpointManifest, ModelPayloadManifest, MuseGlimmerPayloadManifest,
    Qwen4PayloadManifest,
};
pub use state::{CommitOutcome, V5CheckpointRow, V5Pin, V5StoreProfile};
pub use store::V5DiskPrefixStore;
pub use stream::{BlobReadRequest, OwnedBlobRead, StreamBatchTelemetry, V5StreamSession};

#[cfg(test)]
mod tests;
