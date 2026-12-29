use super::crc::crc32c_hw;
use super::io_ops::pread_exact;
use super::{
    get_u32, get_u64, hex_to_raw, is_digest, put_u32, put_u64, round_up_4k, K_BLOCK,
    K_CHUNK_FIXED, K_CHUNK_MAGIC, K_ENTRY_BYTES, K_FORMAT_VERSION, K_HEADER_BYTES,
    K_HEADER_CRC_OFF, K_HEADER_MAGIC, K_SLOT_BASE,
};
use sm75_core::{Result, Sm75Error};
use std::fs::File;

/* ========================================================================= */
/* Binary V5 Header & Chunk codecs                                           */
/* ========================================================================= */

#[derive(Debug, Clone)]
pub(super) struct V5Header {
    pub(super) generation: u64,
    pub(super) incarnation: u64,
    pub(super) identity: String,
    pub(super) parent_inc: u64,
    pub(super) parent_kv: u64,
    pub(super) parent_kv_digest: String,
    pub(super) data_start: u64,
    pub(super) committed: u64,
    pub(super) slot_cap: u64,
    pub(super) slot_gen: [u64; 2],
    pub(super) slot_bytes: [u64; 2],
    pub(super) created_ns: u64,
}

impl Default for V5Header {
    fn default() -> Self {
        Self {
            generation: 0,
            incarnation: 0,
            identity: String::new(),
            parent_inc: 0,
            parent_kv: 0,
            parent_kv_digest: String::new(),
            data_start: K_SLOT_BASE,
            committed: K_SLOT_BASE,
            slot_cap: 0,
            slot_gen: [0, 0],
            slot_bytes: [0, 0],
            created_ns: 0,
        }
    }
}

pub(super) fn encode_header(h: &V5Header) -> Vec<u8> {
    let mut buf = vec![0u8; K_HEADER_BYTES as usize];
    buf[0..8].copy_from_slice(&K_HEADER_MAGIC);
    put_u32(&mut buf, 8, K_FORMAT_VERSION);
    put_u64(&mut buf, 16, h.generation);
    put_u64(&mut buf, 24, h.incarnation);
    let id_b = h.identity.as_bytes();
    let id_n = id_b.len().min(64);
    buf[32..32 + id_n].copy_from_slice(&id_b[..id_n]);
    put_u64(&mut buf, 96, h.parent_inc);
    put_u64(&mut buf, 104, h.parent_kv);
    let dig_b = h.parent_kv_digest.as_bytes();
    let dig_n = dig_b.len().min(64);
    buf[112..112 + dig_n].copy_from_slice(&dig_b[..dig_n]);
    put_u64(&mut buf, 176, h.data_start);
    put_u64(&mut buf, 184, h.committed);
    put_u64(&mut buf, 192, h.slot_cap);
    put_u64(&mut buf, 200, h.slot_gen[0]);
    put_u64(&mut buf, 208, h.slot_bytes[0]);
    put_u64(&mut buf, 216, h.slot_gen[1]);
    put_u64(&mut buf, 224, h.slot_bytes[1]);
    put_u64(&mut buf, 232, h.created_ns);
    let crc = crc32c_hw(0, &buf[..K_HEADER_CRC_OFF]);
    put_u32(&mut buf, K_HEADER_CRC_OFF, crc);
    buf
}

pub(super) enum HeaderDecode {
    Valid(V5Header),
    UnknownVersion,
    Invalid,
}

pub(super) fn decode_header(buf: &[u8]) -> HeaderDecode {
    if buf.len() < K_HEADER_CRC_OFF + 4 {
        return HeaderDecode::Invalid;
    }
    if buf[0..7] == K_HEADER_MAGIC[0..7] && get_u32(buf, 8) != K_FORMAT_VERSION {
        return HeaderDecode::UnknownVersion;
    }
    if buf[0..8] != K_HEADER_MAGIC || get_u32(buf, 8) != K_FORMAT_VERSION {
        return HeaderDecode::Invalid;
    }
    if crc32c_hw(0, &buf[..K_HEADER_CRC_OFF]) != get_u32(buf, K_HEADER_CRC_OFF) {
        return HeaderDecode::Invalid;
    }
    let Ok(identity) = std::str::from_utf8(&buf[32..96]) else {
        return HeaderDecode::Invalid;
    };
    let identity = identity.to_string();
    let parent_kv_digest = if buf[112] == 0 {
        String::new()
    } else {
        match std::str::from_utf8(&buf[112..176]) {
            Ok(s) if is_digest(s) => s.to_string(),
            _ => return HeaderDecode::Invalid,
        }
    };
    let h = V5Header {
        generation: get_u64(buf, 16),
        incarnation: get_u64(buf, 24),
        identity,
        parent_inc: get_u64(buf, 96),
        parent_kv: get_u64(buf, 104),
        parent_kv_digest,
        data_start: get_u64(buf, 176),
        committed: get_u64(buf, 184),
        slot_cap: get_u64(buf, 192),
        slot_gen: [get_u64(buf, 200), get_u64(buf, 216)],
        slot_bytes: [get_u64(buf, 208), get_u64(buf, 224)],
        created_ns: get_u64(buf, 232),
    };
    let expected_data_start = K_SLOT_BASE.saturating_add(h.slot_cap.saturating_mul(2));
    if h.generation > 0
        && h.data_start >= K_SLOT_BASE
        && h.data_start % K_BLOCK == 0
        && h.committed >= h.data_start
        && h.committed % K_BLOCK == 0
        && h.data_start == expected_data_start
        && is_digest(&h.identity)
    {
        HeaderDecode::Valid(h)
    } else {
        HeaderDecode::Invalid
    }
}

pub(super) struct ChunkEntry {
    pub(super) digest: String,
    pub(super) rel: u64,
    pub(super) bytes: u64,
    pub(super) crc: u32,
}

pub(super) struct ParsedChunk {
    pub(super) total: u64,
    pub(super) sequence: u64,
    pub(super) incarnation: u64,
    pub(super) entries: Vec<ChunkEntry>,
    pub(super) kv_json: String,
    pub(super) ckpt_json: String,
}

pub(super) struct ChunkImage<'a> {
    pub(super) header: Vec<u8>,
    pub(super) blobs: Vec<(&'a str, &'a [u8], u32)>,
    pub(super) rel: Vec<u64>,
    pub(super) total: u64,
}

pub(super) fn build_chunk<'a>(
    incarnation: u64,
    sequence: u64,
    blobs: Vec<(&'a str, &'a [u8])>,
    kv_json: &str,
    ckpt_json: &str,
) -> Result<ChunkImage<'a>> {
    let used = K_CHUNK_FIXED + blobs.len() * K_ENTRY_BYTES + kv_json.len() + ckpt_json.len();
    let header_bytes = round_up_4k(used as u64);
    let mut header = vec![0u8; header_bytes as usize];
    let mut rel = Vec::with_capacity(blobs.len());
    let mut hashed_blobs = Vec::with_capacity(blobs.len());
    let mut at = header_bytes;
    for (digest, payload) in blobs {
        let crc = crc32c_hw(0, payload);
        rel.push(at);
        at = at.saturating_add(round_up_4k(payload.len() as u64));
        hashed_blobs.push((digest, payload, crc));
    }
    let total = at;
    header[0..8].copy_from_slice(&K_CHUNK_MAGIC);
    put_u32(&mut header, 8, K_FORMAT_VERSION);
    put_u32(&mut header, 12, hashed_blobs.len() as u32);
    put_u64(&mut header, 16, total);
    put_u64(&mut header, 24, header_bytes);
    put_u64(&mut header, 32, sequence);
    put_u64(&mut header, 40, incarnation);
    put_u32(&mut header, 48, kv_json.len() as u32);
    put_u32(&mut header, 52, ckpt_json.len() as u32);
    put_u32(&mut header, 56, used as u32);

    let mut off = K_CHUNK_FIXED;
    for (i, (digest, payload, crc)) in hashed_blobs.iter().enumerate() {
        let raw = hex_to_raw(digest).ok_or_else(|| {
            Sm75Error::InvalidConfig(format!("invalid sha256 digest in chunk: {digest}"))
        })?;
        header[off..off + 32].copy_from_slice(&raw);
        put_u64(&mut header, off + 32, rel[i]);
        put_u64(&mut header, off + 40, payload.len() as u64);
        put_u32(&mut header, off + 48, *crc);
        off += K_ENTRY_BYTES;
    }
    header[off..off + kv_json.len()].copy_from_slice(kv_json.as_bytes());
    off += kv_json.len();
    header[off..off + ckpt_json.len()].copy_from_slice(ckpt_json.as_bytes());
    // Field [60..64] is zero while computing header CRC32C.
    let hcrc = crc32c_hw(0, &header[..used]);
    put_u32(&mut header, 60, hcrc);

    Ok(ChunkImage {
        header,
        blobs: hashed_blobs,
        rel,
        total,
    })
}

pub(super) fn read_chunk(file: &File, offset: u64, limit: u64) -> std::result::Result<ParsedChunk, &'static str> {
    if offset.saturating_add(K_BLOCK) > limit {
        return Err("cache_short_read");
    }
    let mut h = vec![0u8; K_BLOCK as usize];
    if pread_exact(file, &mut h, offset).is_err() {
        return Err("cache_short_read");
    }
    if h[0..8] != K_CHUNK_MAGIC || get_u32(&h, 8) != K_FORMAT_VERSION {
        return Err("cache_record_header");
    }
    let num_blobs = get_u32(&h, 12);
    let total = get_u64(&h, 16);
    let header_bytes = get_u64(&h, 24);
    let sequence = get_u64(&h, 32);
    let incarnation = get_u64(&h, 40);
    let kv_bytes = get_u32(&h, 48);
    let ckpt_bytes = get_u32(&h, 52);
    let used = get_u32(&h, 56);
    let expected_used = (K_CHUNK_FIXED as u64)
        .saturating_add((num_blobs as u64).saturating_mul(K_ENTRY_BYTES as u64))
        .saturating_add(kv_bytes as u64)
        .saturating_add(ckpt_bytes as u64);
    if header_bytes < K_BLOCK
        || header_bytes % K_BLOCK != 0
        || total < header_bytes
        || total % K_BLOCK != 0
        || offset.saturating_add(total) > limit
        || (used as u64) > header_bytes
        || expected_used != (used as u64)
    {
        return Err("cache_record_bounds");
    }
    if header_bytes > K_BLOCK {
        h.resize(header_bytes as usize, 0);
        if pread_exact(file, &mut h[K_BLOCK as usize..], offset + K_BLOCK).is_err() {
            return Err("cache_short_read");
        }
    }
    let stored_crc = get_u32(&h, 60);
    put_u32(&mut h, 60, 0);
    if crc32c_hw(0, &h[..used as usize]) != stored_crc {
        return Err("cache_record_header_crc");
    }
    let mut off = K_CHUNK_FIXED;
    let mut entries = Vec::with_capacity(num_blobs as usize);
    for _ in 0..num_blobs {
        let digest = hex::encode(&h[off..off + 32]);
        let rel = get_u64(&h, off + 32);
        let bytes = get_u64(&h, off + 40);
        let crc = get_u32(&h, off + 48);
        if rel < header_bytes || rel % K_BLOCK != 0 || rel.saturating_add(bytes) > total {
            return Err("cache_object_bounds");
        }
        entries.push(ChunkEntry {
            digest,
            rel,
            bytes,
            crc,
        });
        off += K_ENTRY_BYTES;
    }
    let kv_json = std::str::from_utf8(&h[off..off + kv_bytes as usize])
        .map_err(|_| "cache_kv_utf8")?
        .to_string();
    off += kv_bytes as usize;
    let ckpt_json = std::str::from_utf8(&h[off..off + ckpt_bytes as usize])
        .map_err(|_| "cache_ckpt_utf8")?
        .to_string();
    Ok(ParsedChunk {
        total,
        sequence,
        incarnation,
        entries,
        kv_json,
        ckpt_json,
    })
}

