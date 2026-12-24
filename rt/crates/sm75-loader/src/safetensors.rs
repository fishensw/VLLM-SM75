//! Pure-Rust zero-copy `memmap2` Safetensors shard & sharded repository parser.

use crate::sha256::Sha256;
use memmap2::{Mmap, MmapOptions};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sm75_core::{Result, Sm75Error};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};

const MAX_HEADER_LEN_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SafeDType {
    Bool,
    U8,
    I8,
    F8E4M3,
    F8E5M2,
    U16,
    I16,
    F16,
    BF16,
    U32,
    I32,
    F32,
    U64,
    I64,
    F64,
}

impl SafeDType {
    pub fn from_tag(tag: &str) -> Result<Self> {
        match tag {
            "BOOL" => Ok(Self::Bool),
            "U8" => Ok(Self::U8),
            "I8" => Ok(Self::I8),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "F8_E5M2" => Ok(Self::F8E5M2),
            "U16" => Ok(Self::U16),
            "I16" => Ok(Self::I16),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "U32" => Ok(Self::U32),
            "I32" => Ok(Self::I32),
            "F32" => Ok(Self::F32),
            "U64" => Ok(Self::U64),
            "I64" => Ok(Self::I64),
            "F64" => Ok(Self::F64),
            other => Err(Sm75Error::Loader(format!(
                "unsupported safetensors dtype tag: {other}"
            ))),
        }
    }

    pub fn as_tag(self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::F8E4M3 => "F8_E4M3",
            Self::F8E5M2 => "F8_E5M2",
            Self::U16 => "U16",
            Self::I16 => "I16",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::U32 => "U32",
            Self::I32 => "I32",
            Self::F32 => "F32",
            Self::U64 => "U64",
            Self::I64 => "I64",
            Self::F64 => "F64",
        }
    }

    pub fn element_bytes(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E4M3 | Self::F8E5M2 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: SafeDType,
    pub shape: Vec<usize>,
    pub data_offsets: (usize, usize),
}

impl TensorMeta {
    pub fn num_elements(&self) -> usize {
        self.shape.iter().copied().fold(1usize, |acc, d| acc.saturating_mul(d))
    }

    pub fn byte_len(&self) -> usize {
        self.data_offsets.1.saturating_sub(self.data_offsets.0)
    }
}

/// Zero-copy borrowed view directly into a memory-mapped safetensors shard.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub meta: &'a TensorMeta,
    pub bytes: &'a [u8],
}

impl<'a> TensorView<'a> {
    #[inline]
    pub fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    #[inline]
    pub fn dtype(&self) -> SafeDType {
        self.meta.dtype
    }

    #[inline]
    pub fn shape(&self) -> &'a [usize] {
        &self.meta.shape
    }

    /// Zero-copy cast to a `bytemuck::Pod` typed slice when alignment & byte length match.
    pub fn as_typed_slice<T: bytemuck::Pod>(&self) -> Result<&'a [T]> {
        bytemuck::try_cast_slice(self.bytes).map_err(|e| {
            Sm75Error::Loader(format!(
                "failed to cast tensor '{}' ({} B) to typed slice: {e}",
                self.meta.name,
                self.bytes.len()
            ))
        })
    }
}

enum ShardBacking {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl ShardBacking {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m.as_ref(),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

/// Single memory-mapped (or in-memory) `.safetensors` file with validated tensor metadata.
pub struct SafetensorsShard {
    name: String,
    backing: ShardBacking,
    header_len: usize,
    data_offset: usize,
    metadata: BTreeMap<String, String>,
    tensors: HashMap<String, TensorMeta>,
}

impl std::fmt::Debug for SafetensorsShard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SafetensorsShard")
            .field("name", &self.name)
            .field("tensor_count", &self.tensors.len())
            .field("file_bytes", &self.backing.as_bytes().len())
            .finish()
    }
}

impl SafetensorsShard {
    /// Open and memory-map a `.safetensors` shard on disk (zero-copy).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref).map_err(|e| {
            Sm75Error::Loader(format!("failed to open {}: {e}", path_ref.display()))
        })?;
        // SAFETY: Safetensors model checkpoints are immutable read-only files.
        let mmap = unsafe { MmapOptions::new().map(&file) }.map_err(|e| {
            Sm75Error::Loader(format!("mmap failed for {}: {e}", path_ref.display()))
        })?;
        let name = path_ref
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path_ref.display().to_string());
        Self::parse(name, ShardBacking::Mmap(mmap))
    }

    /// Parse a safetensors shard directly from an owned byte buffer (useful for tests).
    pub fn from_bytes(name: impl Into<String>, bytes: Vec<u8>) -> Result<Self> {
        Self::parse(name.into(), ShardBacking::Owned(bytes))
    }

    fn parse(name: String, backing: ShardBacking) -> Result<Self> {
        let raw = backing.as_bytes();
        if raw.len() < 8 {
            return Err(Sm75Error::Loader(format!(
                "safetensors shard '{name}' too short ({} bytes)",
                raw.len()
            )));
        }
        let header_len_u64 = u64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]);
        let header_len = usize::try_from(header_len_u64).map_err(|_| {
            Sm75Error::Loader(format!("header length overflow in shard '{name}'"))
        })?;
        if header_len == 0 || header_len > MAX_HEADER_LEN_BYTES {
            return Err(Sm75Error::Loader(format!(
                "invalid safetensors header_len={header_len} in shard '{name}'"
            )));
        }
        let data_offset = 8usize.checked_add(header_len).ok_or_else(|| {
            Sm75Error::Loader(format!("data_offset overflow in shard '{name}'"))
        })?;
        if data_offset > raw.len() {
            return Err(Sm75Error::Loader(format!(
                "safetensors header ({data_offset} B) exceeds file size ({} B) in '{name}'",
                raw.len()
            )));
        }

        let header_str = std::str::from_utf8(&raw[8..data_offset]).map_err(|e| {
            Sm75Error::Loader(format!("non-UTF8 safetensors header in '{name}': {e}"))
        })?;
        let header_val: serde_json::Value = serde_json::from_str(header_str)?;
        let obj = header_val.as_object().ok_or_else(|| {
            Sm75Error::Loader(format!("safetensors header in '{name}' is not a JSON object"))
        })?;

        let data_len = raw.len() - data_offset;
        let mut metadata = BTreeMap::new();
        let mut tensors = HashMap::with_capacity(obj.len());

        for (key, val) in obj {
            if key == "__metadata__" {
                if let Some(meta_obj) = val.as_object() {
                    for (mk, mv) in meta_obj {
                        if let Some(s) = mv.as_str() {
                            metadata.insert(mk.clone(), s.to_string());
                        }
                    }
                }
                continue;
            }
            let entry = val.as_object().ok_or_else(|| {
                Sm75Error::Loader(format!(
                    "tensor entry '{key}' in '{name}' is not a JSON object"
                ))
            })?;
            let dtype_tag = entry
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    Sm75Error::Loader(format!("missing dtype for tensor '{key}' in '{name}'"))
                })?;
            let dtype = SafeDType::from_tag(dtype_tag)?;

            let shape_arr = entry
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    Sm75Error::Loader(format!("missing shape for tensor '{key}' in '{name}'"))
                })?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim in shape_arr {
                let d = dim.as_u64().ok_or_else(|| {
                    Sm75Error::Loader(format!("invalid shape dim in tensor '{key}'"))
                })?;
                shape.push(d as usize);
            }

            let offsets_arr = entry
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .filter(|a| a.len() == 2)
                .ok_or_else(|| {
                    Sm75Error::Loader(format!(
                        "missing/invalid data_offsets for tensor '{key}' in '{name}'"
                    ))
                })?;
            let start = offsets_arr[0].as_u64().ok_or_else(|| {
                Sm75Error::Loader(format!("invalid start offset for tensor '{key}'"))
            })? as usize;
            let end = offsets_arr[1].as_u64().ok_or_else(|| {
                Sm75Error::Loader(format!("invalid end offset for tensor '{key}'"))
            })? as usize;

            if start > end || end > data_len {
                return Err(Sm75Error::Loader(format!(
                    "tensor '{key}' offsets [{start}, {end}) out of bounds for data_len={data_len} in '{name}'"
                )));
            }
            let expected_elems = shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| {
                    Sm75Error::Loader(format!("shape element overflow for tensor '{key}'"))
                })?;
            let expected_bytes = expected_elems
                .checked_mul(dtype.element_bytes())
                .ok_or_else(|| {
                    Sm75Error::Loader(format!("byte length overflow for tensor '{key}'"))
                })?;
            if end - start != expected_bytes {
                return Err(Sm75Error::Loader(format!(
                    "tensor '{key}' byte length mismatch: offsets give {}, shape*dtype gives {expected_bytes}",
                    end - start
                )));
            }

            tensors.insert(
                key.clone(),
                TensorMeta {
                    name: key.clone(),
                    dtype,
                    shape,
                    data_offsets: (start, end),
                },
            );
        }

        Ok(Self {
            name,
            backing,
            header_len,
            data_offset,
            metadata,
            tensors,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn raw_header_bytes(&self) -> &[u8] {
        &self.backing.as_bytes()[8..8 + self.header_len]
    }

    #[inline]
    pub fn raw_file_bytes(&self) -> &[u8] {
        self.backing.as_bytes()
    }

    /// Advise the OS kernel that cached pages for this memory-mapped shard are no longer needed
    /// (e.g. after uploading GPU weights, freeing ~26 GB of Linux page cache for resident PLE).
    pub fn advise_dontneed(&self) {
        #[cfg(target_os = "linux")]
        if let ShardBacking::Mmap(ref m) = self.backing {
            extern "C" {
                fn madvise(
                    addr: *mut std::ffi::c_void,
                    length: usize,
                    advice: std::ffi::c_int,
                ) -> std::ffi::c_int;
            }
            const MADV_DONTNEED: std::ffi::c_int = 4;
            unsafe {
                let _ = madvise(m.as_ptr() as *mut std::ffi::c_void, m.len(), MADV_DONTNEED);
            }
        }
    }

    /// Advise the OS kernel to expect random-access page lookups (disables wasteful 128 KB readahead).
    pub fn advise_random(&self) {
        #[cfg(unix)]
        if let ShardBacking::Mmap(ref m) = self.backing {
            let _ = m.advise(memmap2::Advice::Random);
        }
    }

    /// Advise the OS kernel to prefetch sequential pages ahead of bulk RAM copy.
    pub fn advise_sequential(&self) {
        #[cfg(unix)]
        if let ShardBacking::Mmap(ref m) = self.backing {
            let _ = m.advise(memmap2::Advice::Sequential);
        }
    }

    #[inline]
    pub fn data_offset(&self) -> usize {
        self.data_offset
    }

    pub fn tensor_file_range(&self, name: &str) -> Result<(usize, usize, SafeDType)> {
        let meta = self.tensors.get(name).ok_or_else(|| {
            Sm75Error::Loader(format!("tensor '{name}' not found in shard '{}'", self.name))
        })?;
        Ok((
            self.data_offset + meta.data_offsets.0,
            meta.byte_len(),
            meta.dtype,
        ))
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn tensor_meta(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(|s| s.as_str())
    }

    pub fn tensor_view(&self, name: &str) -> Result<TensorView<'_>> {
        let meta = self.tensors.get(name).ok_or_else(|| {
            Sm75Error::Loader(format!("tensor '{name}' not found in shard '{}'", self.name))
        })?;
        let start = self.data_offset + meta.data_offsets.0;
        let end = self.data_offset + meta.data_offsets.1;
        Ok(TensorView {
            meta,
            bytes: &self.backing.as_bytes()[start..end],
        })
    }

    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.values().map(|m| m.byte_len() as u64).sum()
    }
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndexJson {
    #[serde(default)]
    metadata: BTreeMap<String, serde_json::Value>,
    weight_map: BTreeMap<String, String>,
}

/// Unified zero-copy view across a single-file or sharded HuggingFace safetensors checkpoint.
pub struct SafetensorsRepo {
    root_path: Option<PathBuf>,
    shards: Vec<SafetensorsShard>,
    tensor_to_shard: HashMap<String, usize>,
    index_metadata: BTreeMap<String, String>,
}

impl std::fmt::Debug for SafetensorsRepo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SafetensorsRepo")
            .field("root_path", &self.root_path)
            .field("shard_count", &self.shards.len())
            .field("tensor_count", &self.tensor_to_shard.len())
            .finish()
    }
}

impl SafetensorsRepo {
    /// Open either a single `.safetensors` file or a model directory containing
    /// `model.safetensors.index.json` or `model.safetensors`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let root = path.as_ref();
        if root.is_file() {
            let shard = SafetensorsShard::open(root)?;
            let mut repo = Self::from_shards(vec![shard])?;
            repo.root_path = Some(root.to_path_buf());
            return Ok(repo);
        }

        let index_path = root.join("model.safetensors.index.json");
        if index_path.exists() {
            let raw = std::fs::read_to_string(&index_path)?;
            let index: SafetensorsIndexJson = serde_json::from_str(&raw)?;
            let unique_files: BTreeSet<String> = index.weight_map.values().cloned().collect();
            let shard_paths: Vec<PathBuf> = unique_files.into_iter().map(|f| root.join(f)).collect();

            let shards: Result<Vec<SafetensorsShard>> = shard_paths
                .par_iter()
                .map(|p| SafetensorsShard::open(p))
                .collect();
            let shards = shards?;

            let mut shard_by_name = HashMap::with_capacity(shards.len());
            for (idx, shard) in shards.iter().enumerate() {
                shard_by_name.insert(shard.name().to_string(), idx);
            }
            let mut tensor_to_shard = HashMap::with_capacity(index.weight_map.len());
            for (tensor_name, file_name) in &index.weight_map {
                let &shard_idx = shard_by_name.get(file_name).ok_or_else(|| {
                    Sm75Error::Loader(format!(
                        "weight_map references shard '{file_name}' for '{tensor_name}' which was not loaded"
                    ))
                })?;
                if shards[shard_idx].tensor_meta(tensor_name).is_none() {
                    return Err(Sm75Error::Loader(format!(
                        "tensor '{tensor_name}' listed in index.json missing from shard '{file_name}'"
                    )));
                }
                tensor_to_shard.insert(tensor_name.clone(), shard_idx);
            }

            let mut index_metadata = BTreeMap::new();
            for (k, v) in index.metadata {
                index_metadata.insert(k, v.to_string());
            }

            tracing::info!(
                path = %root.display(),
                shards = shards.len(),
                tensors = tensor_to_shard.len(),
                "opened sharded SafetensorsRepo via memmap2"
            );

            return Ok(Self {
                root_path: Some(root.to_path_buf()),
                shards,
                tensor_to_shard,
                index_metadata,
            });
        }

        let single = root.join("model.safetensors");
        if single.exists() {
            let shard = SafetensorsShard::open(&single)?;
            let mut repo = Self::from_shards(vec![shard])?;
            repo.root_path = Some(root.to_path_buf());
            return Ok(repo);
        }

        // Fallback: scan for any `.safetensors` files in directory (sorted deterministically).
        let mut found = Vec::new();
        for entry in std::fs::read_dir(root)? {
            let entry = entry?;
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                found.push(p);
            }
        }
        found.sort();
        if found.is_empty() {
            return Err(Sm75Error::Loader(format!(
                "no .safetensors shards found in {}",
                root.display()
            )));
        }
        let shards: Result<Vec<SafetensorsShard>> = found
            .par_iter()
            .map(|p| SafetensorsShard::open(p))
            .collect();
        let mut repo = Self::from_shards(shards?)?;
        repo.root_path = Some(root.to_path_buf());
        Ok(repo)
    }

    pub fn from_shards(shards: Vec<SafetensorsShard>) -> Result<Self> {
        let mut tensor_to_shard = HashMap::new();
        for (idx, shard) in shards.iter().enumerate() {
            for name in shard.tensor_names() {
                if tensor_to_shard.insert(name.to_string(), idx).is_some() {
                    return Err(Sm75Error::Loader(format!(
                        "duplicate tensor '{name}' across safetensors shards"
                    )));
                }
            }
        }
        Ok(Self {
            root_path: None,
            shards,
            tensor_to_shard,
            index_metadata: BTreeMap::new(),
        })
    }

    pub fn root_path(&self) -> Option<&Path> {
        self.root_path.as_deref()
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn tensor_count(&self) -> usize {
        self.tensor_to_shard.len()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensor_to_shard.contains_key(name)
    }

    pub fn index_metadata(&self) -> &BTreeMap<String, String> {
        &self.index_metadata
    }

    pub fn tensor_names_sorted(&self) -> Vec<String> {
        let mut names: Vec<String> = self.tensor_to_shard.keys().cloned().collect();
        names.sort();
        names
    }

    pub fn tensor_meta(&self, name: &str) -> Option<&TensorMeta> {
        let &shard_idx = self.tensor_to_shard.get(name)?;
        self.shards[shard_idx].tensor_meta(name)
    }

    pub fn tensor_view(&self, name: &str) -> Result<TensorView<'_>> {
        let &shard_idx = self.tensor_to_shard.get(name).ok_or_else(|| {
            Sm75Error::Loader(format!("tensor '{name}' not found in SafetensorsRepo"))
        })?;
        self.shards[shard_idx].tensor_view(name)
    }

    pub fn total_tensor_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.total_tensor_bytes()).sum()
    }

    /// Deterministic SHA-256 fingerprint across all sorted shard names and raw JSON headers
    /// (O(header size), instantaneous even for 40 GiB checkpoints!).
    pub fn header_fingerprint_sha256(&self) -> [u8; 32] {
        let mut order: Vec<usize> = (0..self.shards.len()).collect();
        order.sort_by(|&a, &b| self.shards[a].name().cmp(self.shards[b].name()));
        let mut hasher = Sha256::new();
        hasher.update(b"SM75_SAFETENSORS_HEADERS_V1");
        for idx in order {
            let s = &self.shards[idx];
            hasher.update(&(s.name().len() as u64).to_le_bytes());
            hasher.update(s.name().as_bytes());
            let hdr = s.raw_header_bytes();
            hasher.update(&(hdr.len() as u64).to_le_bytes());
            hasher.update(hdr);
        }
        hasher.finalize()
    }
}

/// Deterministic pure-Rust encoder producing valid `.safetensors` bytes (for tests & tooling).
pub fn encode_safetensors_bytes(
    tensors: &[(&str, SafeDType, &[usize], &[u8])],
    metadata: Option<&BTreeMap<String, String>>,
) -> Vec<u8> {
    let mut header_map = serde_json::Map::new();
    if let Some(meta) = metadata {
        let mut m = serde_json::Map::new();
        for (k, v) in meta {
            m.insert(k.clone(), serde_json::Value::String(v.clone()));
        }
        header_map.insert("__metadata__".to_string(), serde_json::Value::Object(m));
    }

    let mut cursor = 0usize;
    let mut data_total = 0usize;
    for &(name, dtype, shape, bytes) in tensors {
        let start = cursor;
        let end = start + bytes.len();
        cursor = end;
        data_total += bytes.len();

        let mut entry = serde_json::Map::new();
        entry.insert(
            "dtype".to_string(),
            serde_json::Value::String(dtype.as_tag().to_string()),
        );
        entry.insert(
            "shape".to_string(),
            serde_json::Value::Array(
                shape
                    .iter()
                    .map(|&d| serde_json::Value::Number((d as u64).into()))
                    .collect(),
            ),
        );
        entry.insert(
            "data_offsets".to_string(),
            serde_json::Value::Array(vec![
                serde_json::Value::Number((start as u64).into()),
                serde_json::Value::Number((end as u64).into()),
            ]),
        );
        header_map.insert(name.to_string(), serde_json::Value::Object(entry));
    }

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))
        .expect("JSON header serialization cannot fail");
    // Pad JSON header with spaces so data starts on an 8-byte boundary (standard practice).
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }

    let mut out = Vec::with_capacity(8 + header_bytes.len() + data_total);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for &(_, _, _, bytes) in tensors {
        out.extend_from_slice(bytes);
    }
    out
}
