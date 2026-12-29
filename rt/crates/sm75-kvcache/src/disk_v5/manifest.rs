use super::{is_digest, sha256_hex};
use crate::offload::KvReplicaGroup;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sm75_core::config::MUSE_SWA_RING_CAP;

/* ========================================================================= */
/* Dual-model typed checkpoint manifests (Qwen4 + Muse-Glimmer)              */
/* ========================================================================= */

/// Content-addressed blob reference (`{"sha256": <64-hex>, "bytes": <u64>}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlobRef {
    pub sha256: String,
    pub bytes: u64,
}

impl BlobRef {
    pub fn new(sha256: String, bytes: u64) -> Self {
        Self { sha256, bytes }
    }

    pub fn from_payload(payload: &[u8]) -> Self {
        Self {
            sha256: sha256_hex(payload),
            bytes: payload.len() as u64,
        }
    }

    pub fn to_json_value(&self) -> Value {
        serde_json::json!({
            "sha256": self.sha256,
            "bytes": self.bytes,
        })
    }
}

/// Qwen4 4-pool checkpoint payload descriptor.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4PayloadManifest {
    /// Pool 1: QSA K/V pages.
    #[serde(default)]
    pub pool1_qsa_kv: Vec<BlobRef>,
    /// Pool 2: QSA MQA Indexer `compressed_k_cache` pages.
    #[serde(default)]
    pub pool2_indexer_k: Vec<BlobRef>,
    /// Pool 3: GDN FP32 recurrent SSM state snapshots.
    #[serde(default)]
    pub pool3_gdn_ssm: Vec<BlobRef>,
    /// Pool 3: GDN FP16 causal conv1d state snapshots.
    #[serde(default)]
    pub pool3_gdn_conv: Vec<BlobRef>,
    /// Pool 4: PLE dilated conv1d state snapshots.
    #[serde(default)]
    pub pool4_ple_conv: Vec<BlobRef>,
}

impl Qwen4PayloadManifest {
    pub fn collect_refs(&self, out: &mut Vec<BlobRef>) {
        out.extend(self.pool1_qsa_kv.iter().cloned());
        out.extend(self.pool2_indexer_k.iter().cloned());
        out.extend(self.pool3_gdn_ssm.iter().cloned());
        out.extend(self.pool3_gdn_conv.iter().cloned());
        out.extend(self.pool4_ple_conv.iter().cloned());
    }
}

fn default_muse_swa_ring_cap() -> u32 {
    MUSE_SWA_RING_CAP
}

/// Muse-Glimmer hybrid SWA/Global checkpoint payload descriptor honoring `KvReplicaGroup`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MuseGlimmerPayloadManifest {
    /// Pool 1B: Global NoPE K/V pages (written only by replica-group leader rank).
    #[serde(default)]
    pub pool1b_global_nope_kv: Vec<BlobRef>,
    /// Pool 1A: `SwaRing` 2064 FP16 snapshot stored in checkpoint / ping-pong slot.
    #[serde(default)]
    pub pool1a_swa_ring_snapshot: Option<BlobRef>,
    /// Physical SWA ring buffer capacity (default `2064`).
    #[serde(default = "default_muse_swa_ring_cap")]
    pub swa_ring_cap: u32,
    /// Sequence write position inside `SwaRing` at capture time.
    #[serde(default)]
    pub swa_ring_pos: u64,
    /// `KvReplicaGroup` identifier.
    #[serde(default)]
    pub replica_group_id: u32,
    /// Rank designated as SSD writer for this replica group.
    #[serde(default)]
    pub replica_leader_rank: u32,
    /// True iff this rank is the replica-group leader (`KvReplicaGroup::is_leader`).
    #[serde(default = "default_true")]
    pub is_replica_leader: bool,
    /// Explicit marker set when a non-leader rank skips redundant SSD writes.
    #[serde(default)]
    pub skipped_non_leader: bool,
}

fn default_true() -> bool {
    true
}

impl Default for MuseGlimmerPayloadManifest {
    fn default() -> Self {
        Self {
            pool1b_global_nope_kv: Vec::new(),
            pool1a_swa_ring_snapshot: None,
            swa_ring_cap: MUSE_SWA_RING_CAP,
            swa_ring_pos: 0,
            replica_group_id: 0,
            replica_leader_rank: 0,
            is_replica_leader: true,
            skipped_non_leader: false,
        }
    }
}

impl MuseGlimmerPayloadManifest {
    /// Build a manifest bound to `KvReplicaGroup`, marking non-leaders so redundant writes are skipped.
    pub fn from_replica_group(
        group: KvReplicaGroup,
        pool1b_global_nope_kv: Vec<BlobRef>,
        pool1a_swa_ring_snapshot: Option<BlobRef>,
        swa_ring_pos: u64,
    ) -> Self {
        Self {
            pool1b_global_nope_kv,
            pool1a_swa_ring_snapshot,
            swa_ring_cap: MUSE_SWA_RING_CAP,
            swa_ring_pos,
            replica_group_id: group.group_id,
            replica_leader_rank: group.leader_rank,
            is_replica_leader: group.is_leader,
            skipped_non_leader: !group.is_leader,
        }
    }

    /// Returns `true` only for replica-group leader ranks allowed to write to SSD.
    #[inline]
    pub fn should_write_to_ssd(&self) -> bool {
        self.is_replica_leader && !self.skipped_non_leader
    }

    pub fn collect_refs(&self, out: &mut Vec<BlobRef>) {
        out.extend(self.pool1b_global_nope_kv.iter().cloned());
        if let Some(ref swa) = self.pool1a_swa_ring_snapshot {
            out.push(swa.clone());
        }
    }
}

/// Model-typed checkpoint payload descriptor covering both Qwen4 and Muse-Glimmer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "arch", rename_all = "snake_case")]
pub enum ModelPayloadManifest {
    Qwen4(Qwen4PayloadManifest),
    MuseGlimmer(MuseGlimmerPayloadManifest),
}

impl ModelPayloadManifest {
    pub fn collect_refs(&self, out: &mut Vec<BlobRef>) {
        match self {
            Self::Qwen4(q) => q.collect_refs(out),
            Self::MuseGlimmer(m) => m.collect_refs(out),
        }
    }

    /// Returns `true` when this payload represents a non-leader Muse replica rank.
    pub fn should_skip_non_leader(&self) -> bool {
        matches!(self, Self::MuseGlimmer(m) if !m.should_write_to_ssd())
    }
}

fn default_prefix_kind() -> String {
    "prefix".to_string()
}

/// Top-level checkpoint manifest persisted inside V5 chunk logs / ping-pong slots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiskCheckpointManifest {
    pub key: String,
    pub identity: String,
    #[serde(default)]
    pub family: String,
    #[serde(default = "default_prefix_kind")]
    pub kind: String,
    #[serde(default)]
    pub length: u32,
    #[serde(default)]
    pub prefix: String,
    #[serde(default)]
    pub provenance: String,
    #[serde(default)]
    pub kv_dtype: String,
    #[serde(default)]
    pub layout: String,
    #[serde(default)]
    pub page_identity: Vec<String>,
    /// Ordered KV bundles; branching references parent prefix indices `0..m` without copying.
    #[serde(default)]
    pub kv_bundles: Vec<Value>,
    /// Off-grid prompt-end checkpoints use dual ping-pong slots instead of permanent chunk logs.
    #[serde(default)]
    pub prompt_end: bool,
    /// Optional model-typed payload descriptor (Qwen4 4-pool or Muse-Glimmer Pool 1B + 1A SWA ring).
    #[serde(default)]
    pub payload: Option<ModelPayloadManifest>,
    #[serde(default)]
    pub created_ns: u64,
}

impl DiskCheckpointManifest {
    /// Collect all `BlobRef`s referenced by `kv_bundles` and typed `payload`.
    pub fn collect_refs(&self) -> Vec<BlobRef> {
        let mut out = Vec::new();
        for b in &self.kv_bundles {
            collect_refs_from_value(b, &mut out);
        }
        if let Some(ref p) = self.payload {
            p.collect_refs(&mut out);
        }
        out
    }

    /// Returns `true` when non-leader Muse replica ranks must skip redundant SSD writes.
    pub fn should_skip_non_leader(&self) -> bool {
        self.payload
            .as_ref()
            .is_some_and(ModelPayloadManifest::should_skip_non_leader)
    }

    /// Return the state-only manifest (with `kv_bundles` stripped for separate chain storage).
    pub(super) fn as_record(&self, kv_count: u64, created_ns: u64) -> StoredCkptRecord {
        StoredCkptRecord {
            key: self.key.clone(),
            identity: self.identity.clone(),
            family: if self.family.is_empty() {
                self.identity.clone()
            } else {
                self.family.clone()
            },
            kind: if self.kind.is_empty() {
                default_prefix_kind()
            } else {
                self.kind.clone()
            },
            length: self.length,
            prefix: self.prefix.clone(),
            provenance: self.provenance.clone(),
            kv_dtype: self.kv_dtype.clone(),
            layout: self.layout.clone(),
            page_identity: self.page_identity.clone(),
            prompt_end: self.prompt_end,
            payload: self.payload.clone(),
            created_ns,
            kv_count,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct StoredCkptRecord {
    pub(super) key: String,
    pub(super) identity: String,
    pub(super) family: String,
    pub(super) kind: String,
    pub(super) length: u32,
    pub(super) prefix: String,
    pub(super) provenance: String,
    pub(super) kv_dtype: String,
    pub(super) layout: String,
    #[serde(default)]
    pub(super) page_identity: Vec<String>,
    #[serde(default)]
    pub(super) prompt_end: bool,
    #[serde(default)]
    pub(super) payload: Option<ModelPayloadManifest>,
    pub(super) created_ns: u64,
    pub(super) kv_count: u64,
}

impl StoredCkptRecord {
    pub(super) fn collect_state_refs(&self) -> Vec<BlobRef> {
        let mut out = Vec::new();
        if let Some(ref p) = self.payload {
            p.collect_refs(&mut out);
        }
        out
    }

    pub(super) fn to_manifest(&self, kv_bundles: Vec<Value>) -> DiskCheckpointManifest {
        DiskCheckpointManifest {
            key: self.key.clone(),
            identity: self.identity.clone(),
            family: self.family.clone(),
            kind: self.kind.clone(),
            length: self.length,
            prefix: self.prefix.clone(),
            provenance: self.provenance.clone(),
            kv_dtype: self.kv_dtype.clone(),
            layout: self.layout.clone(),
            page_identity: self.page_identity.clone(),
            kv_bundles,
            prompt_end: self.prompt_end,
            payload: self.payload.clone(),
            created_ns: self.created_ns,
        }
    }
}

pub(super) fn collect_refs_from_value(value: &Value, out: &mut Vec<BlobRef>) {
    match value {
        Value::Array(items) => {
            for item in items {
                collect_refs_from_value(item, out);
            }
        }
        Value::Object(map) => {
            if let (Some(Value::String(hash)), Some(bytes_val)) =
                (map.get("sha256"), map.get("bytes"))
            {
                if let Some(bytes) = bytes_val.as_u64() {
                    if is_digest(hash) {
                        out.push(BlobRef {
                            sha256: hash.clone(),
                            bytes,
                        });
                        return;
                    }
                }
            }
            for item in map.values() {
                collect_refs_from_value(item, out);
            }
        }
        _ => {}
    }
}

