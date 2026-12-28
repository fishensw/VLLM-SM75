//! Versioned, fail-closed Muse SWA + Draft boundary fingerprint and serialization contract.
//!
//! Binds every persisted all-rank SWA ring boundary snapshot to:
//! - model identity (`model_arch`, `model_id`, `model_revision`),
//! - parallel topology (`tp`, `dp`, `ep`, `dcp`),
//! - KV dtype and quantization scheme,
//! - speculative decoding mode and draft model identity/revision,
//! - multimodal block-hash version,
//! - SWA ring capacity and per-rank payload integrity (`CRC32C` + `SHA-256`).
//!
//! Persistence reuses the existing V5 SSD primitives (`crc32c_hw`, `sha256_hex`,
//! `V5DiskPrefixStore::{put_metadata, get_metadata, put_mm_blob, get_mm_blob}`) or an atomic
//! sidecar file inside a caller-supplied directory. No separate disk engine is introduced.

use crate::disk_v5::{crc32c_hw, sha256_hex, V5DiskPrefixStore};
use serde::{Deserialize, Serialize};
use sm75_core::config::MUSE_SWA_RING_CAP;
use sm75_core::{Result, Sm75Config, Sm75Error, SpecMode};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Binary envelope magic bytes for serialized Muse SWA boundary snapshots.
pub const MUSE_SWA_BOUNDARY_MAGIC: [u8; 8] = *b"MSWABND1";

/// Current version of the Muse SWA + Draft boundary contract.
pub const MUSE_SWA_BOUNDARY_CONTRACT_VERSION: u32 = 1;

/// Default media block-hash version bound into new boundary snapshots.
///
/// Matches the per-block overlapping media extra-key domain (`MUSE_MM_BLOCK_EXTRA_DOMAIN`,
/// `muse-radix-mm-block-v2`).
pub const MUSE_MEDIA_HASH_VERSION: u32 = 2;

/// Fixed envelope header length: `magic(8) + version(4) + manifest_len(4) + manifest_crc32c(4)`.
const ENVELOPE_HEADER_BYTES: usize = 8 + 4 + 4 + 4;

/// Fixed per-rank header length: `rank(4) + plane_len(8) + plane_crc32c(4)`.
const PLANE_HEADER_BYTES: usize = 4 + 8 + 4;

/// Namespace prefix for V5 metadata entries storing Muse SWA boundary manifests.
const V5_META_PREFIX: &str = "muse_swa_boundary_v1:";

/// Namespace prefix for V5 blob entries storing Muse SWA boundary rank planes.
const V5_BLOB_PREFIX: &str = "muse_swa_plane_v1:";

/// Complete compatibility fingerprint required to match before reusing a Muse SWA boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MuseBoundaryFingerprint {
    pub contract_version: u32,
    pub model_arch: String,
    pub model_id: String,
    pub model_revision: String,
    pub tp: u32,
    pub dp: u32,
    pub ep: u32,
    pub dcp: u32,
    pub kv_dtype: String,
    pub quant_scheme: String,
    pub spec_mode: String,
    pub spec_num_tokens: u32,
    pub spec_block_size: u32,
    pub draft_model_id: String,
    pub draft_model_revision: String,
    pub media_hash_version: u32,
    pub swa_ring_cap: u32,
}

impl MuseBoundaryFingerprint {
    /// Build a fingerprint from a runtime `Sm75Config` and explicit revision/version tags.
    pub fn from_config(
        cfg: &Sm75Config,
        model_revision: impl Into<String>,
        draft_model_revision: impl Into<String>,
        media_hash_version: u32,
    ) -> Self {
        let (spec_block_size, draft_model_id, draft_rev) = match &cfg.spec_mode {
            SpecMode::Off | SpecMode::Mtp { .. } => (0, String::new(), String::new()),
            SpecMode::DFlash2 {
                draft_model_path,
                block_size,
                ..
            }
            | SpecMode::DSpark {
                draft_model_path,
                block_size,
                ..
            } => (
                *block_size,
                draft_model_path.clone(),
                draft_model_revision.into(),
            ),
        };
        Self {
            contract_version: MUSE_SWA_BOUNDARY_CONTRACT_VERSION,
            model_arch: format!("{:?}", cfg.arch),
            model_id: cfg.model_path.clone(),
            model_revision: model_revision.into(),
            tp: cfg.topology.tp,
            dp: cfg.topology.dp,
            ep: cfg.topology.ep,
            dcp: cfg.topology.dcp,
            kv_dtype: format!("{:?}", cfg.kv_dtype),
            quant_scheme: format!("{:?}", cfg.quant),
            spec_mode: cfg.spec_mode.method_name().to_string(),
            spec_num_tokens: cfg.spec_mode.num_draft_tokens(),
            spec_block_size,
            draft_model_id,
            draft_model_revision: draft_rev,
            media_hash_version,
            swa_ring_cap: MUSE_SWA_RING_CAP,
        }
    }

    /// Deterministic canonical JSON representation (struct fields serialize in declaration order).
    pub fn canonical_json(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|e| {
            Sm75Error::InvalidConfig(format!("muse boundary fingerprint encode failed: {e}"))
        })
    }

    /// SHA-256 hex digest of the canonical fingerprint representation.
    pub fn digest_hex(&self) -> Result<String> {
        let json = self.canonical_json()?;
        Ok(sha256_hex(json.as_bytes()))
    }

    /// Fail-closed field-by-field comparison against the expected runtime fingerprint.
    pub fn validate_match(&self, expected: &Self) -> Result<()> {
        if self.contract_version != expected.contract_version {
            return Err(mismatch(
                "contract_version",
                &self.contract_version,
                &expected.contract_version,
            ));
        }
        if self.model_arch != expected.model_arch {
            return Err(mismatch("model_arch", &self.model_arch, &expected.model_arch));
        }
        if self.model_id != expected.model_id {
            return Err(mismatch("model_id", &self.model_id, &expected.model_id));
        }
        if self.model_revision != expected.model_revision {
            return Err(mismatch(
                "model_revision",
                &self.model_revision,
                &expected.model_revision,
            ));
        }
        if self.tp != expected.tp {
            return Err(mismatch("tp", &self.tp, &expected.tp));
        }
        if self.dp != expected.dp {
            return Err(mismatch("dp", &self.dp, &expected.dp));
        }
        if self.ep != expected.ep {
            return Err(mismatch("ep", &self.ep, &expected.ep));
        }
        if self.dcp != expected.dcp {
            return Err(mismatch("dcp", &self.dcp, &expected.dcp));
        }
        if self.kv_dtype != expected.kv_dtype {
            return Err(mismatch("kv_dtype", &self.kv_dtype, &expected.kv_dtype));
        }
        if self.quant_scheme != expected.quant_scheme {
            return Err(mismatch(
                "quant_scheme",
                &self.quant_scheme,
                &expected.quant_scheme,
            ));
        }
        if self.spec_mode != expected.spec_mode {
            return Err(mismatch("spec_mode", &self.spec_mode, &expected.spec_mode));
        }
        if self.spec_num_tokens != expected.spec_num_tokens {
            return Err(mismatch(
                "spec_num_tokens",
                &self.spec_num_tokens,
                &expected.spec_num_tokens,
            ));
        }
        if self.spec_block_size != expected.spec_block_size {
            return Err(mismatch(
                "spec_block_size",
                &self.spec_block_size,
                &expected.spec_block_size,
            ));
        }
        if self.draft_model_id != expected.draft_model_id {
            return Err(mismatch(
                "draft_model_id",
                &self.draft_model_id,
                &expected.draft_model_id,
            ));
        }
        if self.draft_model_revision != expected.draft_model_revision {
            return Err(mismatch(
                "draft_model_revision",
                &self.draft_model_revision,
                &expected.draft_model_revision,
            ));
        }
        if self.media_hash_version != expected.media_hash_version {
            return Err(mismatch(
                "media_hash_version",
                &self.media_hash_version,
                &expected.media_hash_version,
            ));
        }
        if self.swa_ring_cap != expected.swa_ring_cap {
            return Err(mismatch(
                "swa_ring_cap",
                &self.swa_ring_cap,
                &expected.swa_ring_cap,
            ));
        }
        Ok(())
    }
}

fn mismatch<T: std::fmt::Display>(field: &str, found: &T, expected: &T) -> Sm75Error {
    Sm75Error::InvalidConfig(format!(
        "muse boundary fingerprint mismatch on {field}: found={found}, expected={expected}"
    ))
}

/// Integrity metadata for a single rank's serialized SWA ring plane.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MuseRankPlaneMeta {
    pub rank: u32,
    pub byte_len: u64,
    pub crc32c: u32,
    pub sha256: String,
}

/// Versioned manifest describing an all-rank Muse SWA + Draft boundary snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MuseBoundarySnapshot {
    pub contract_version: u32,
    pub fingerprint: MuseBoundaryFingerprint,
    pub fingerprint_digest: String,
    pub logical_hash: u64,
    pub keys: Vec<u64>,
    pub tokens: u64,
    pub expected_ranks: u32,
    pub ranks: Vec<MuseRankPlaneMeta>,
    pub payload_crc32c: u32,
}

impl MuseBoundarySnapshot {
    /// Build a manifest from a fingerprint, boundary metadata, and all-rank byte payloads.
    pub fn build(
        fingerprint: MuseBoundaryFingerprint,
        logical_hash: u64,
        keys: Vec<u64>,
        tokens: u64,
        payloads: &[&[u8]],
    ) -> Result<Self> {
        let expected_ranks = fingerprint.tp;
        validate_payload_planes(expected_ranks, payloads)?;
        let fingerprint_digest = fingerprint.digest_hex()?;

        let mut ranks = Vec::with_capacity(payloads.len());
        let mut agg_crc = 0u32;
        for (idx, plane) in payloads.iter().enumerate() {
            let crc = crc32c_hw(0, plane);
            agg_crc = crc32c_hw(agg_crc, plane);
            ranks.push(MuseRankPlaneMeta {
                rank: idx as u32,
                byte_len: plane.len() as u64,
                crc32c: crc,
                sha256: sha256_hex(plane),
            });
        }

        Ok(Self {
            contract_version: MUSE_SWA_BOUNDARY_CONTRACT_VERSION,
            fingerprint,
            fingerprint_digest,
            logical_hash,
            keys,
            tokens,
            expected_ranks,
            ranks,
            payload_crc32c: agg_crc,
        })
    }

    /// Compute the deterministic storage key binding fingerprint digest and logical hash.
    pub fn storage_key(&self) -> String {
        snapshot_storage_key(&self.fingerprint_digest, self.logical_hash)
    }

    /// Verify manifest self-consistency and compatibility with `expected_fp`.
    pub fn validate_header(&self, expected_fp: &MuseBoundaryFingerprint) -> Result<()> {
        if self.contract_version != MUSE_SWA_BOUNDARY_CONTRACT_VERSION {
            return Err(mismatch(
                "contract_version",
                &self.contract_version,
                &MUSE_SWA_BOUNDARY_CONTRACT_VERSION,
            ));
        }
        let recomputed_digest = self.fingerprint.digest_hex()?;
        if self.fingerprint_digest != recomputed_digest {
            return Err(Sm75Error::InvalidConfig(format!(
                "muse boundary fingerprint_digest mismatch: found={}, computed={recomputed_digest}",
                self.fingerprint_digest
            )));
        }
        self.fingerprint.validate_match(expected_fp)?;
        if self.expected_ranks == 0 {
            return Err(Sm75Error::InvalidConfig(
                "muse boundary expected_ranks must be > 0".to_string(),
            ));
        }
        if self.ranks.len() != self.expected_ranks as usize {
            return Err(Sm75Error::InvalidConfig(format!(
                "muse boundary rank plane count mismatch: found={}, expected={}",
                self.ranks.len(),
                self.expected_ranks
            )));
        }
        let first_len = self.ranks[0].byte_len;
        if first_len == 0 {
            return Err(Sm75Error::InvalidConfig(
                "muse boundary rank plane length must be > 0".to_string(),
            ));
        }
        for (idx, meta) in self.ranks.iter().enumerate() {
            if meta.rank != idx as u32 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "muse boundary rank plane order mismatch at index {idx}: found rank {}",
                    meta.rank
                )));
            }
            if meta.byte_len != first_len {
                return Err(Sm75Error::InvalidConfig(format!(
                    "muse boundary rank {} byte_len mismatch: found={}, expected={first_len}",
                    meta.rank, meta.byte_len
                )));
            }
        }
        Ok(())
    }

    /// Encode this manifest and its rank payloads into a self-contained binary envelope.
    pub fn encode_envelope(&self, payloads: &[&[u8]]) -> Result<Vec<u8>> {
        validate_payload_planes(self.expected_ranks, payloads)?;
        let manifest_bytes = serde_json::to_vec(self).map_err(|e| {
            Sm75Error::InvalidConfig(format!("muse boundary manifest encode failed: {e}"))
        })?;
        let manifest_len: u32 = manifest_bytes.len().try_into().map_err(|_| {
            Sm75Error::InvalidConfig("muse boundary manifest exceeds u32 length".to_string())
        })?;
        let manifest_crc = crc32c_hw(0, &manifest_bytes);

        let total_plane_bytes: usize = payloads
            .iter()
            .map(|p| PLANE_HEADER_BYTES + p.len())
            .sum();
        let mut out = Vec::with_capacity(
            ENVELOPE_HEADER_BYTES + manifest_bytes.len() + total_plane_bytes,
        );
        out.extend_from_slice(&MUSE_SWA_BOUNDARY_MAGIC);
        out.extend_from_slice(&MUSE_SWA_BOUNDARY_CONTRACT_VERSION.to_le_bytes());
        out.extend_from_slice(&manifest_len.to_le_bytes());
        out.extend_from_slice(&manifest_crc.to_le_bytes());
        out.extend_from_slice(&manifest_bytes);

        for (idx, plane) in payloads.iter().enumerate() {
            let meta = &self.ranks[idx];
            if meta.byte_len != plane.len() as u64 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "muse boundary rank {idx} length mismatch during encode"
                )));
            }
            let crc = crc32c_hw(0, plane);
            if meta.crc32c != crc {
                return Err(Sm75Error::InvalidConfig(format!(
                    "muse boundary rank {idx} crc32c mismatch during encode"
                )));
            }
            out.extend_from_slice(&(idx as u32).to_le_bytes());
            out.extend_from_slice(&(plane.len() as u64).to_le_bytes());
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(plane);
        }

        Ok(out)
    }

    /// Decode and strictly verify a binary envelope against `expected_fp`.
    pub fn decode_envelope(
        bytes: &[u8],
        expected_fp: &MuseBoundaryFingerprint,
    ) -> Result<(Self, Vec<Vec<u8>>)> {
        if bytes.len() < ENVELOPE_HEADER_BYTES {
            return Err(corrupt("truncated envelope header"));
        }
        let mut pos = 0;
        let magic = &bytes[pos..pos + 8];
        if magic != MUSE_SWA_BOUNDARY_MAGIC {
            return Err(corrupt("invalid envelope magic"));
        }
        pos += 8;

        let version = read_u32_le(bytes, &mut pos)?;
        if version != MUSE_SWA_BOUNDARY_CONTRACT_VERSION {
            return Err(mismatch(
                "contract_version",
                &version,
                &MUSE_SWA_BOUNDARY_CONTRACT_VERSION,
            ));
        }

        let manifest_len = read_u32_le(bytes, &mut pos)? as usize;
        let manifest_crc = read_u32_le(bytes, &mut pos)?;
        let manifest_bytes = read_slice(bytes, &mut pos, manifest_len, "truncated manifest")?;
        let actual_manifest_crc = crc32c_hw(0, manifest_bytes);
        if actual_manifest_crc != manifest_crc {
            return Err(corrupt("manifest crc32c mismatch"));
        }

        let manifest: Self = serde_json::from_slice(manifest_bytes)
            .map_err(|e| corrupt(&format!("invalid manifest json: {e}")))?;
        manifest.validate_header(expected_fp)?;

        let mut planes = Vec::with_capacity(manifest.expected_ranks as usize);
        let mut agg_crc = 0u32;
        for meta in &manifest.ranks {
            let rank = read_u32_le(bytes, &mut pos)?;
            if rank != meta.rank {
                return Err(corrupt(&format!(
                    "rank header mismatch: found={rank}, expected={}",
                    meta.rank
                )));
            }
            let plane_len = read_u64_le(bytes, &mut pos)?;
            if plane_len != meta.byte_len {
                return Err(corrupt(&format!(
                    "rank {rank} byte_len mismatch: found={plane_len}, expected={}",
                    meta.byte_len
                )));
            }
            let plane_crc = read_u32_le(bytes, &mut pos)?;
            let plane_len_usize: usize = plane_len
                .try_into()
                .map_err(|_| corrupt("plane_len exceeds platform usize"))?;
            let plane = read_slice(bytes, &mut pos, plane_len_usize, "truncated rank plane")?;
            let actual_crc = crc32c_hw(0, plane);
            if actual_crc != plane_crc || actual_crc != meta.crc32c {
                return Err(corrupt(&format!("rank {rank} crc32c mismatch")));
            }
            let actual_sha = sha256_hex(plane);
            if actual_sha != meta.sha256 {
                return Err(corrupt(&format!("rank {rank} sha256 mismatch")));
            }
            agg_crc = crc32c_hw(agg_crc, plane);
            planes.push(plane.to_vec());
        }

        if agg_crc != manifest.payload_crc32c {
            return Err(corrupt("aggregate payload_crc32c mismatch"));
        }
        if pos != bytes.len() {
            return Err(corrupt("unexpected trailing bytes after last rank plane"));
        }

        Ok((manifest, planes))
    }

    /// Persist this snapshot atomically as a sidecar envelope file inside `dir`.
    pub fn persist_to_dir(&self, dir: &Path, payloads: &[&[u8]]) -> Result<PathBuf> {
        fs::create_dir_all(dir)?;
        let encoded = self.encode_envelope(payloads)?;
        let filename = envelope_filename(&self.fingerprint_digest, self.logical_hash);
        let final_path = dir.join(&filename);
        let temp_path = dir.join(format!("{filename}.tmp"));
        let mut f = File::create(&temp_path)?;
        f.write_all(&encoded)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&temp_path, &final_path)?;
        Ok(final_path)
    }

    /// Load and strictly validate a sidecar envelope file from `dir`.
    pub fn load_from_dir(
        dir: &Path,
        logical_hash: u64,
        expected_fp: &MuseBoundaryFingerprint,
    ) -> Result<(Self, Vec<Vec<u8>>)> {
        let digest = expected_fp.digest_hex()?;
        let path = dir.join(envelope_filename(&digest, logical_hash));
        let bytes = fs::read(&path)?;
        Self::decode_envelope(&bytes, expected_fp)
    }

    /// Persist manifest metadata and all rank planes into an existing `V5DiskPrefixStore`.
    pub fn persist_to_v5_store(
        &self,
        store: &V5DiskPrefixStore,
        payloads: &[&[u8]],
    ) -> Result<String> {
        validate_payload_planes(self.expected_ranks, payloads)?;
        let key = self.storage_key();
        for (idx, plane) in payloads.iter().enumerate() {
            let meta = &self.ranks[idx];
            if meta.byte_len != plane.len() as u64 || meta.crc32c != crc32c_hw(0, plane) {
                return Err(Sm75Error::InvalidConfig(format!(
                    "muse boundary rank {idx} integrity mismatch before v5 persist"
                )));
            }
            let blob_key = plane_blob_key(&key, idx as u32);
            store.put_mm_blob(&blob_key, plane)?;
        }
        let manifest_json = serde_json::to_string(self).map_err(|e| {
            Sm75Error::InvalidConfig(format!("muse boundary manifest encode failed: {e}"))
        })?;
        store.put_metadata(&format!("{V5_META_PREFIX}{key}"), &manifest_json)?;
        Ok(key)
    }

    /// Reload and strictly validate manifest and all rank planes from a `V5DiskPrefixStore`.
    pub fn load_from_v5_store(
        store: &V5DiskPrefixStore,
        key: &str,
        expected_fp: &MuseBoundaryFingerprint,
    ) -> Result<(Self, Vec<Vec<u8>>)> {
        let manifest_json = store.get_metadata(&format!("{V5_META_PREFIX}{key}"))?;
        let manifest: Self = serde_json::from_str(&manifest_json)
            .map_err(|e| corrupt(&format!("invalid v5 manifest json: {e}")))?;
        manifest.validate_header(expected_fp)?;
        let expected_key = manifest.storage_key();
        if key != expected_key {
            return Err(Sm75Error::InvalidConfig(format!(
                "muse boundary storage key mismatch: requested={key}, manifest={expected_key}"
            )));
        }

        let mut planes = Vec::with_capacity(manifest.expected_ranks as usize);
        let mut agg_crc = 0u32;
        for meta in &manifest.ranks {
            let blob_key = plane_blob_key(&expected_key, meta.rank);
            let plane = store.get_mm_blob(&blob_key)?;
            if plane.len() as u64 != meta.byte_len {
                return Err(corrupt(&format!(
                    "v5 rank {} byte_len mismatch: found={}, expected={}",
                    meta.rank,
                    plane.len(),
                    meta.byte_len
                )));
            }
            let actual_crc = crc32c_hw(0, &plane);
            if actual_crc != meta.crc32c {
                return Err(corrupt(&format!("v5 rank {} crc32c mismatch", meta.rank)));
            }
            let actual_sha = sha256_hex(&plane);
            if actual_sha != meta.sha256 {
                return Err(corrupt(&format!("v5 rank {} sha256 mismatch", meta.rank)));
            }
            agg_crc = crc32c_hw(agg_crc, &plane);
            planes.push(plane);
        }

        if agg_crc != manifest.payload_crc32c {
            return Err(corrupt("v5 aggregate payload_crc32c mismatch"));
        }

        Ok((manifest, planes))
    }
}

/// Deterministic storage key combining fingerprint digest and logical boundary hash.
pub fn snapshot_storage_key(fingerprint_digest: &str, logical_hash: u64) -> String {
    format!("{fingerprint_digest}:{logical_hash:016x}")
}

fn plane_blob_key(storage_key: &str, rank: u32) -> String {
    format!("{V5_BLOB_PREFIX}{storage_key}:r{rank}")
}

fn envelope_filename(fingerprint_digest: &str, logical_hash: u64) -> String {
    let prefix = &fingerprint_digest[..fingerprint_digest.len().min(16)];
    format!("muse-swa-{prefix}-{logical_hash:016x}.mswabnd")
}

fn validate_payload_planes(expected_ranks: u32, payloads: &[&[u8]]) -> Result<()> {
    if expected_ranks == 0 {
        return Err(Sm75Error::InvalidConfig(
            "muse boundary expected_ranks must be > 0".to_string(),
        ));
    }
    if payloads.len() != expected_ranks as usize {
        return Err(Sm75Error::InvalidConfig(format!(
            "muse boundary rank plane count mismatch: found={}, expected={expected_ranks}",
            payloads.len()
        )));
    }
    let first_len = payloads[0].len();
    if first_len == 0 {
        return Err(Sm75Error::InvalidConfig(
            "muse boundary rank plane payload must be non-empty".to_string(),
        ));
    }
    for (idx, plane) in payloads.iter().enumerate().skip(1) {
        if plane.len() != first_len {
            return Err(Sm75Error::InvalidConfig(format!(
                "muse boundary rank {idx} length mismatch: found={}, expected={first_len}",
                plane.len()
            )));
        }
    }
    Ok(())
}

fn corrupt(msg: &str) -> Sm75Error {
    Sm75Error::InvalidConfig(format!("corrupt muse boundary snapshot: {msg}"))
}

fn read_u32_le(bytes: &[u8], pos: &mut usize) -> Result<u32> {
    let s = read_slice(bytes, pos, 4, "truncated u32")?;
    Ok(u32::from_le_bytes(s.try_into().unwrap()))
}

fn read_u64_le(bytes: &[u8], pos: &mut usize) -> Result<u64> {
    let s = read_slice(bytes, pos, 8, "truncated u64")?;
    Ok(u64::from_le_bytes(s.try_into().unwrap()))
}

fn read_slice<'a>(bytes: &'a [u8], pos: &mut usize, len: usize, msg: &str) -> Result<&'a [u8]> {
    let end = pos
        .checked_add(len)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| corrupt(msg))?;
    let slice = &bytes[*pos..end];
    *pos = end;
    Ok(slice)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_core::config::SsdPrefixCacheConfig;
    use sm75_core::{KvCacheDType, ModelArch, ParallelTopology, QuantScheme};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn test_config() -> Sm75Config {
        let mut cfg = Sm75Config {
            model_path: "/models/muse-glimmer-15-30b".to_string(),
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            topology: ParallelTopology {
                tp: 4,
                dp: 1,
                ep: 1,
                dcp: 1,
            },
            spec_mode: SpecMode::DFlash2 {
                draft_model_path: "/models/dflash2-7".to_string(),
                num_spec_tokens: 7,
                block_size: 8,
            },
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        cfg
    }

    fn base_fp() -> MuseBoundaryFingerprint {
        MuseBoundaryFingerprint::from_config(&test_config(), "rev-a1", "draft-rev-1", 1)
    }

    fn sample_planes(ranks: usize, len: usize) -> Vec<Vec<u8>> {
        (0..ranks)
            .map(|r| {
                (0..len)
                    .map(|i| ((i.wrapping_mul(31) ^ r.wrapping_mul(17)) & 0xff) as u8)
                    .collect()
            })
            .collect()
    }

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "sm75_muse_boundary_{label}_{}_{nanos}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn round_trip_envelope_and_dir_persist() {
        let fp = base_fp();
        let planes = sample_planes(4, 256);
        let refs: Vec<&[u8]> = planes.iter().map(Vec::as_slice).collect();
        let snap = MuseBoundarySnapshot::build(
            fp.clone(),
            0xdead_beef_cafe_babe,
            vec![11, 22, 33],
            2048,
            &refs,
        )
        .unwrap();

        let encoded = snap.encode_envelope(&refs).unwrap();
        let (decoded, decoded_planes) =
            MuseBoundarySnapshot::decode_envelope(&encoded, &fp).unwrap();
        assert_eq!(decoded, snap);
        assert_eq!(decoded_planes, planes);

        let dir = temp_dir("dir_rt");
        let path = snap.persist_to_dir(&dir, &refs).unwrap();
        assert!(path.exists());
        let (loaded, loaded_planes) =
            MuseBoundarySnapshot::load_from_dir(&dir, snap.logical_hash, &fp).unwrap();
        assert_eq!(loaded, snap);
        assert_eq!(loaded_planes, planes);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn round_trip_v5_store_persist_and_missing_plane_rejection() {
        let dir = temp_dir("v5_rt");
        let ssd_cfg = SsdPrefixCacheConfig {
            ssd_cache_dir: Some(dir.to_string_lossy().into_owned()),
            ssd_cache_max_gb: 1,
            ssd_cache_direct_io: false,
            ..Default::default()
        };
        let store = V5DiskPrefixStore::open(&dir, &ssd_cfg).unwrap();

        let fp = base_fp();
        let planes = sample_planes(4, 128);
        let refs: Vec<&[u8]> = planes.iter().map(Vec::as_slice).collect();
        let snap = MuseBoundarySnapshot::build(fp.clone(), 0x1234, vec![1, 2], 4096, &refs).unwrap();

        let key = snap.persist_to_v5_store(&store, &refs).unwrap();
        let (loaded, loaded_planes) =
            MuseBoundarySnapshot::load_from_v5_store(&store, &key, &fp).unwrap();
        assert_eq!(loaded, snap);
        assert_eq!(loaded_planes, planes);

        // Wrong fingerprint must fail closed.
        let mut wrong_fp = fp.clone();
        wrong_fp.model_revision = "rev-b2".to_string();
        let err = MuseBoundarySnapshot::load_from_v5_store(&store, &key, &wrong_fp).unwrap_err();
        assert!(err.to_string().contains("model_revision"), "got: {err}");

        // Delete one rank plane blob and confirm fail-closed reload.
        let blob_key = plane_blob_key(&key, 2);
        let blob_path = store
            .root()
            .join("mm")
            .join(format!("{}.mm", sha256_hex(blob_key.as_bytes())));
        fs::remove_file(blob_path).unwrap();
        assert!(MuseBoundarySnapshot::load_from_v5_store(&store, &key, &fp).is_err());

        // Overwrite a remaining plane blob with corrupted bytes and confirm CRC rejection.
        let blob_key0 = plane_blob_key(&key, 0);
        let mut corrupt_plane = planes[0].clone();
        corrupt_plane[0] ^= 0x55;
        store.put_mm_blob(&blob_key0, &corrupt_plane).unwrap();
        // Recreate rank 2 so we hit CRC32C check on rank 0 first.
        store.put_mm_blob(&plane_blob_key(&key, 2), &planes[2]).unwrap();
        let err = MuseBoundarySnapshot::load_from_v5_store(&store, &key, &fp).unwrap_err();
        assert!(err.to_string().contains("crc32c"), "got: {err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_every_mismatched_fingerprint_dimension() {
        let fp = base_fp();
        let planes = sample_planes(4, 64);
        let refs: Vec<&[u8]> = planes.iter().map(Vec::as_slice).collect();
        let snap = MuseBoundarySnapshot::build(fp.clone(), 0x42, vec![7], 2048, &refs).unwrap();
        let encoded = snap.encode_envelope(&refs).unwrap();

        let cases: Vec<(&str, Box<dyn Fn(&mut MuseBoundaryFingerprint)>)> = vec![
            ("contract_version", Box::new(|f| f.contract_version += 1)),
            ("model_arch", Box::new(|f| f.model_arch = "Qwen4Moe35BA3B".into())),
            ("model_id", Box::new(|f| f.model_id = "/models/other".into())),
            ("model_revision", Box::new(|f| f.model_revision = "rev-other".into())),
            ("tp", Box::new(|f| f.tp = 2)),
            ("dp", Box::new(|f| f.dp = 2)),
            ("ep", Box::new(|f| f.ep = 2)),
            ("dcp", Box::new(|f| f.dcp = 2)),
            ("kv_dtype", Box::new(|f| f.kv_dtype = "Nvfp4".into())),
            ("quant_scheme", Box::new(|f| f.quant_scheme = "Fp8".into())),
            ("spec_mode", Box::new(|f| f.spec_mode = "off".into())),
            ("spec_num_tokens", Box::new(|f| f.spec_num_tokens = 3)),
            ("spec_block_size", Box::new(|f| f.spec_block_size = 16)),
            ("draft_model_id", Box::new(|f| f.draft_model_id = "/models/other-draft".into())),
            ("draft_model_revision", Box::new(|f| f.draft_model_revision = "draft-rev-2".into())),
            ("media_hash_version", Box::new(|f| f.media_hash_version += 1)),
            ("swa_ring_cap", Box::new(|f| f.swa_ring_cap += 16)),
        ];

        for (field, mutate) in cases {
            let mut expected = fp.clone();
            mutate(&mut expected);
            assert_ne!(fp.digest_hex().unwrap(), expected.digest_hex().unwrap(), "{field}");
            let err = MuseBoundarySnapshot::decode_envelope(&encoded, &expected).unwrap_err();
            assert!(
                err.to_string().contains(field),
                "expected error mentioning {field}, got: {err}"
            );
        }
    }

    #[test]
    fn rejects_corrupt_truncated_trailing_and_invalid_planes() {
        let fp = base_fp();
        let planes = sample_planes(4, 64);
        let refs: Vec<&[u8]> = planes.iter().map(Vec::as_slice).collect();
        let snap = MuseBoundarySnapshot::build(fp.clone(), 0x99, vec![5], 2048, &refs).unwrap();
        let encoded = snap.encode_envelope(&refs).unwrap();

        // Bad magic
        let mut bad = encoded.clone();
        bad[0] ^= 0xff;
        assert!(MuseBoundarySnapshot::decode_envelope(&bad, &fp).is_err());

        // Bad envelope version
        let mut bad = encoded.clone();
        bad[8] = 99;
        assert!(MuseBoundarySnapshot::decode_envelope(&bad, &fp).is_err());

        // Truncated header, manifest, and payload
        for len in [0, 4, ENVELOPE_HEADER_BYTES, encoded.len() / 2, encoded.len() - 1] {
            assert!(MuseBoundarySnapshot::decode_envelope(&encoded[..len], &fp).is_err());
        }

        // Trailing garbage byte
        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(MuseBoundarySnapshot::decode_envelope(&trailing, &fp).is_err());

        // Corrupted manifest byte
        let mut bad = encoded.clone();
        bad[ENVELOPE_HEADER_BYTES + 2] ^= 0x01;
        assert!(MuseBoundarySnapshot::decode_envelope(&bad, &fp).is_err());

        // Corrupted rank plane byte
        let mut bad = encoded.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0x01;
        assert!(MuseBoundarySnapshot::decode_envelope(&bad, &fp).is_err());

        // Missing rank plane at build time
        assert!(MuseBoundarySnapshot::build(fp.clone(), 1, vec![1], 2048, &refs[..3]).is_err());

        // Empty plane at build time
        let empty: [&[u8]; 4] = [&[], &[], &[], &[]];
        assert!(MuseBoundarySnapshot::build(fp.clone(), 1, vec![1], 2048, &empty).is_err());

        // Non-uniform plane lengths at build time
        let uneven: [&[u8]; 4] = [&planes[0], &planes[1], &planes[2], &planes[3][..32]];
        assert!(MuseBoundarySnapshot::build(fp.clone(), 1, vec![1], 2048, &uneven).is_err());
    }

    #[test]
    fn canonical_json_is_deterministic_and_handles_spec_off() {
        let mut cfg = test_config();
        cfg.spec_mode = SpecMode::Off;
        let fp1 = MuseBoundaryFingerprint::from_config(&cfg, "rev-1", "ignored-draft-rev", 1);
        let fp2 = MuseBoundaryFingerprint::from_config(&cfg, "rev-1", "other-draft-rev", 1);
        assert_eq!(fp1.canonical_json().unwrap(), fp2.canonical_json().unwrap());
        assert_eq!(fp1.digest_hex().unwrap(), fp2.digest_hex().unwrap());
        assert_eq!(fp1.spec_mode, "off");
        assert_eq!(fp1.draft_model_id, "");
        assert_eq!(fp1.draft_model_revision, "");
    }
}
