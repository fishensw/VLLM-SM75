//! `.sm75pack` v2 binary pre-repacked weight cache (`SM75PK02` magic, `1 MiB` fixed header region,
//! single-pass streaming `8 MiB BufWriter`, SHA-256 header/optional payload checksums, and
//! positional `pread` reader) enabling `<10 s` warm restarts on 4×/8× Tesla T10.

use crate::recipe::LayerPrecision;
use crate::safetensors::SafeDType;
use crate::sha256::{sha256_hex, Sha256};
use memmap2::{Mmap, MmapOptions};
use serde::{Deserialize, Serialize};
use sm75_core::{ParallelTopology, Result, Sm75Error};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const SM75PACK_MAGIC: &[u8; 8] = b"SM75PK02";
pub const SM75PACK_MAGIC_V1: &[u8; 8] = b"SM75PK01";
pub const SM75PACK_FORMAT_VERSION: u32 = 2;
/// Fixed binary header struct size at file offset `0..192`.
pub const SM75PACK_HEADER_BYTES: usize = 192;
/// Reserved fixed header region size (`1 MiB`); tensor payload begins here.
pub const SM75PACK_RESERVED_HEADER_BYTES: usize = 1_048_576;
/// Alignment of the tensor payload section start (`4096 B`).
pub const SM75PACK_SECTION_ALIGN: usize = 4096;
/// Per-tensor alignment inside the payload section (`256 B`).
pub const SM75PACK_PAYLOAD_ALIGN: usize = 256;
/// Streaming writer buffer capacity (`8 MiB`).
pub const SM75PACK_WRITE_BUF_BYTES: usize = 8 * 1024 * 1024;
/// Payload checksum streaming read chunk size (`8 MiB`).
const PAYLOAD_VERIFY_CHUNK_BYTES: usize = 8 * 1024 * 1024;

pub const SM75PACK_FLAG_REPACKED_SM75: u32 = 1 << 0;
pub const SM75PACK_FLAG_HAS_PAYLOAD_SHA256: u32 = 1 << 1;

const HEADER_PREFIX_BYTES: usize = 160;
const MAX_MANIFEST_BYTES: usize = SM75PACK_RESERVED_HEADER_BYTES - SM75PACK_HEADER_BYTES;

#[cfg(all(
    target_os = "linux",
    target_pointer_width = "64",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
extern "C" {
    fn posix_fadvise(
        fd: std::ffi::c_int,
        offset: i64,
        len: i64,
        advice: std::ffi::c_int,
    ) -> std::ffi::c_int;
}

#[cfg(all(
    target_os = "linux",
    target_pointer_width = "64",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const POSIX_FADV_SEQUENTIAL: std::ffi::c_int = 2;
#[cfg(all(
    target_os = "linux",
    target_pointer_width = "64",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const POSIX_FADV_DONTNEED: std::ffi::c_int = 4;

#[inline]
fn align_up_u64(v: u64, align: u64) -> Result<u64> {
    let mask = align - 1;
    v.checked_add(mask)
        .map(|x| x & !mask)
        .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack offset alignment overflow at {v}")))
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_u64_le(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sm75PackHeader {
    pub format_version: u32,
    pub flags: u32,
    pub tp_rank: u32,
    pub tp_size: u32,
    pub ep_size: u32,
    pub dcp_size: u32,
    pub fingerprint_sha256: [u8; 32],
    pub manifest_offset: u64,
    pub manifest_len: u64,
    pub payload_offset: u64,
    pub payload_len: u64,
    pub payload_checksum_sha256: [u8; 32],
    pub header_checksum_sha256: [u8; 32],
}

impl Sm75PackHeader {
    #[inline]
    pub fn is_repacked_sm75(&self) -> bool {
        (self.flags & SM75PACK_FLAG_REPACKED_SM75) != 0
    }

    #[inline]
    pub fn has_payload_checksum(&self) -> bool {
        (self.flags & SM75PACK_FLAG_HAS_PAYLOAD_SHA256) != 0
    }

    #[inline]
    pub fn total_file_bytes(&self) -> Option<u64> {
        self.payload_offset.checked_add(self.payload_len)
    }

    fn encode_prefix_160(&self) -> [u8; HEADER_PREFIX_BYTES] {
        let mut buf = [0u8; HEADER_PREFIX_BYTES];
        buf[0..8].copy_from_slice(SM75PACK_MAGIC);
        buf[8..12].copy_from_slice(&self.format_version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.flags.to_le_bytes());
        buf[16..20].copy_from_slice(&self.tp_rank.to_le_bytes());
        buf[20..24].copy_from_slice(&self.tp_size.to_le_bytes());
        buf[24..28].copy_from_slice(&self.ep_size.to_le_bytes());
        buf[28..32].copy_from_slice(&self.dcp_size.to_le_bytes());
        buf[32..64].copy_from_slice(&self.fingerprint_sha256);
        buf[64..72].copy_from_slice(&self.manifest_offset.to_le_bytes());
        buf[72..80].copy_from_slice(&self.manifest_len.to_le_bytes());
        buf[80..88].copy_from_slice(&self.payload_offset.to_le_bytes());
        buf[88..96].copy_from_slice(&self.payload_len.to_le_bytes());
        buf[96..128].copy_from_slice(&self.payload_checksum_sha256);
        // bytes 128..160 reserved (zeroed)
        buf
    }

    pub fn encode(&self) -> [u8; SM75PACK_HEADER_BYTES] {
        let mut buf = [0u8; SM75PACK_HEADER_BYTES];
        buf[0..HEADER_PREFIX_BYTES].copy_from_slice(&self.encode_prefix_160());
        buf[HEADER_PREFIX_BYTES..SM75PACK_HEADER_BYTES]
            .copy_from_slice(&self.header_checksum_sha256);
        buf
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < SM75PACK_HEADER_BYTES {
            return Err(Sm75Error::Loader(format!(
                ".sm75pack header truncated ({} < {SM75PACK_HEADER_BYTES} bytes)",
                bytes.len()
            )));
        }
        let magic = &bytes[0..8];
        if magic == SM75PACK_MAGIC_V1 {
            return Err(Sm75Error::Loader(
                "legacy .sm75pack v1 (SM75PK01) is unsupported; expected SM75PK02 (format_version=2), rebuild pack cache"
                    .to_string(),
            ));
        }
        if magic != SM75PACK_MAGIC {
            return Err(Sm75Error::Loader(format!(
                "invalid .sm75pack magic: expected SM75PK02, got {magic:?}"
            )));
        }
        let format_version = read_u32_le(bytes, 8);
        if format_version != SM75PACK_FORMAT_VERSION {
            return Err(Sm75Error::Loader(format!(
                "unsupported .sm75pack format_version={format_version} (expected {SM75PACK_FORMAT_VERSION})"
            )));
        }
        let flags = read_u32_le(bytes, 12);
        let tp_rank = read_u32_le(bytes, 16);
        let tp_size = read_u32_le(bytes, 20);
        let ep_size = read_u32_le(bytes, 24);
        let dcp_size = read_u32_le(bytes, 28);
        let mut fingerprint_sha256 = [0u8; 32];
        fingerprint_sha256.copy_from_slice(&bytes[32..64]);
        let manifest_offset = read_u64_le(bytes, 64);
        let manifest_len = read_u64_le(bytes, 72);
        let payload_offset = read_u64_le(bytes, 80);
        let payload_len = read_u64_le(bytes, 88);
        let mut payload_checksum_sha256 = [0u8; 32];
        payload_checksum_sha256.copy_from_slice(&bytes[96..128]);
        let mut header_checksum_sha256 = [0u8; 32];
        header_checksum_sha256.copy_from_slice(&bytes[160..192]);

        Ok(Self {
            format_version,
            flags,
            tp_rank,
            tp_size,
            ep_size,
            dcp_size,
            fingerprint_sha256,
            manifest_offset,
            manifest_len,
            payload_offset,
            payload_len,
            payload_checksum_sha256,
            header_checksum_sha256,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sm75PackEntry {
    pub name: String,
    pub dtype: SafeDType,
    pub shape: Vec<usize>,
    pub precision: LayerPrecision,
    pub repacked_for_sm75: bool,
    pub payload_offset: u64,
    pub payload_len: u64,
    #[serde(default)]
    pub bs_is_humming_layout: bool,
    #[serde(default)]
    pub scale2: Option<f32>,
    #[serde(default)]
    pub sqnr_fallback_flags: u32,
    #[serde(default)]
    pub failed_experts: Vec<u16>,
    #[serde(default)]
    pub quant_kind: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Sm75PackManifest {
    pub entries: Vec<Sm75PackEntry>,
}

impl Sm75PackManifest {
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub fn total_payload_bytes(&self) -> u64 {
        self.entries
            .iter()
            .fold(0u64, |acc, e| acc.saturating_add(e.payload_len))
    }

    pub fn find_entry(&self, name: &str) -> Option<&Sm75PackEntry> {
        self.entries.iter().find(|e| e.name == name)
    }
}

/// Optional quantization/layout metadata stored in each `.sm75pack` v2 manifest entry.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PackEntryMeta {
    pub bs_is_humming_layout: bool,
    pub scale2: Option<f32>,
    pub sqnr_fallback_flags: u32,
    pub failed_experts: Vec<u16>,
    pub quant_kind: String,
}

/// Input tensor record passed to `StreamingSm75PackWriter` / `Sm75PackWriter`.
pub struct PackTensorInput<'a> {
    pub name: String,
    pub dtype: SafeDType,
    pub shape: Vec<usize>,
    pub precision: LayerPrecision,
    pub repacked_for_sm75: bool,
    pub bs_is_humming_layout: bool,
    pub scale2: Option<f32>,
    pub sqnr_fallback_flags: u32,
    pub failed_experts: Vec<u16>,
    pub quant_kind: String,
    pub data: &'a [u8],
}

impl<'a> PackTensorInput<'a> {
    pub fn meta(&self) -> PackEntryMeta {
        PackEntryMeta {
            bs_is_humming_layout: self.bs_is_humming_layout,
            scale2: self.scale2,
            sqnr_fallback_flags: self.sqnr_fallback_flags,
            failed_experts: self.failed_experts.clone(),
            quant_kind: self.quant_kind.clone(),
        }
    }
}

/// Single-pass streaming `.sm75pack` v2 writer (`8 MiB BufWriter`, `1 MiB` reserved header).
///
/// Tensor payloads are written sequentially starting at `SM75PACK_RESERVED_HEADER_BYTES`
/// (each tensor `256 B` aligned). Calling `finish()` flushes the payload, seeks to byte `0`,
/// writes the fixed header and JSON manifest with SHA-256 checksums, and calls `sync_data()`.
pub struct StreamingSm75PackWriter {
    writer: BufWriter<File>,
    tp_rank: u32,
    topology: ParallelTopology,
    fingerprint_sha256: [u8; 32],
    repacked: bool,
    entries: Vec<Sm75PackEntry>,
    seen_names: HashSet<String>,
    payload_cursor: u64,
    payload_hasher: Option<Sha256>,
}

impl StreamingSm75PackWriter {
    pub fn create(
        path: impl AsRef<Path>,
        tp_rank: u32,
        topology: ParallelTopology,
        fingerprint_sha256: [u8; 32],
        repacked: bool,
    ) -> Result<Self> {
        let file = File::create(path.as_ref()).map_err(|e| {
            Sm75Error::Loader(format!(
                "failed to create .sm75pack {}: {e}",
                path.as_ref().display()
            ))
        })?;
        Self::create_from_file(file, tp_rank, topology, fingerprint_sha256, repacked)
    }

    pub fn create_from_file(
        mut file: File,
        tp_rank: u32,
        topology: ParallelTopology,
        fingerprint_sha256: [u8; 32],
        repacked: bool,
    ) -> Result<Self> {
        file.seek(SeekFrom::Start(SM75PACK_RESERVED_HEADER_BYTES as u64))?;
        Ok(Self {
            writer: BufWriter::with_capacity(SM75PACK_WRITE_BUF_BYTES, file),
            tp_rank,
            topology,
            fingerprint_sha256,
            repacked,
            entries: Vec::new(),
            seen_names: HashSet::new(),
            payload_cursor: 0,
            payload_hasher: None,
        })
    }

    /// Enable or disable streaming SHA-256 checksumming over the payload region.
    /// Must be called before writing the first tensor.
    pub fn with_payload_checksum(mut self, enabled: bool) -> Result<Self> {
        if self.payload_cursor > 0 || !self.entries.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "StreamingSm75PackWriter::with_payload_checksum must be set before writing tensors"
                    .to_string(),
            ));
        }
        self.payload_hasher = if enabled { Some(Sha256::new()) } else { None };
        Ok(self)
    }

    #[inline]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn payload_bytes_written(&self) -> u64 {
        self.payload_cursor
    }

    fn write_padding_zeros(&mut self, pad: usize) -> Result<()> {
        if pad == 0 {
            return Ok(());
        }
        let zeros = [0u8; SM75PACK_PAYLOAD_ALIGN];
        let mut rem = pad;
        while rem > 0 {
            let take = rem.min(zeros.len());
            self.writer.write_all(&zeros[..take])?;
            if let Some(ref mut hasher) = self.payload_hasher {
                hasher.update(&zeros[..take]);
            }
            rem -= take;
        }
        Ok(())
    }

    pub fn write_tensor(&mut self, input: &PackTensorInput<'_>) -> Result<&Sm75PackEntry> {
        self.write_tensor_with_parts(
            input.name.clone(),
            input.dtype,
            input.shape.clone(),
            input.precision,
            input.repacked_for_sm75,
            input.meta(),
            &[input.data],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_entry_bytes(
        &mut self,
        name: String,
        dtype: SafeDType,
        shape: Vec<usize>,
        precision: LayerPrecision,
        repacked_for_sm75: bool,
        meta: PackEntryMeta,
        data: &[u8],
    ) -> Result<&Sm75PackEntry> {
        self.write_tensor_with_parts(name, dtype, shape, precision, repacked_for_sm75, meta, &[data])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_tensor_with_parts(
        &mut self,
        name: String,
        dtype: SafeDType,
        shape: Vec<usize>,
        precision: LayerPrecision,
        repacked_for_sm75: bool,
        meta: PackEntryMeta,
        parts: &[&[u8]],
    ) -> Result<&Sm75PackEntry> {
        if self.seen_names.contains(&name) {
            return Err(Sm75Error::Loader(format!(
                "duplicate tensor name '{name}' in .sm75pack writer"
            )));
        }
        if let Some(s2) = meta.scale2 {
            if !s2.is_finite() {
                return Err(Sm75Error::Loader(format!(
                    "non-finite scale2 ({s2}) for tensor '{name}' in .sm75pack writer"
                )));
            }
        }
        let mut total_len = 0u64;
        for part in parts {
            total_len = total_len
                .checked_add(part.len() as u64)
                .ok_or_else(|| Sm75Error::Loader("pack tensor byte length overflow".to_string()))?;
        }

        let aligned_offset = align_up_u64(self.payload_cursor, SM75PACK_PAYLOAD_ALIGN as u64)?;
        let pad = (aligned_offset - self.payload_cursor) as usize;
        self.write_padding_zeros(pad)?;
        self.payload_cursor = aligned_offset;

        for part in parts {
            if !part.is_empty() {
                self.writer.write_all(part)?;
                if let Some(ref mut hasher) = self.payload_hasher {
                    hasher.update(part);
                }
            }
        }
        self.payload_cursor = self
            .payload_cursor
            .checked_add(total_len)
            .ok_or_else(|| Sm75Error::Loader(".sm75pack payload size overflow".to_string()))?;

        let entry = Sm75PackEntry {
            name: name.clone(),
            dtype,
            shape,
            precision,
            repacked_for_sm75,
            payload_offset: aligned_offset,
            payload_len: total_len,
            bs_is_humming_layout: meta.bs_is_humming_layout,
            scale2: meta.scale2,
            sqnr_fallback_flags: meta.sqnr_fallback_flags,
            failed_experts: meta.failed_experts,
            quant_kind: meta.quant_kind,
        };
        self.seen_names.insert(name);
        self.entries.push(entry);
        self.entries
            .last()
            .ok_or_else(|| Sm75Error::Internal("pack writer entries unexpectedly empty".to_string()))
    }

    /// Flush buffered payload bytes, seek back to offset `0` to write the fixed v2 header
    /// and JSON manifest with SHA-256 checksums, and call `sync_data()`.
    pub fn finish(mut self) -> Result<Sm75PackHeader> {
        self.writer.flush()?;
        let mut file = self
            .writer
            .into_inner()
            .map_err(|e| Sm75Error::Io(e.into_error()))?;

        if self.payload_cursor == 0 {
            file.set_len(SM75PACK_RESERVED_HEADER_BYTES as u64)?;
        }

        let manifest_bytes = serde_json::to_vec(&Sm75PackManifest {
            entries: self.entries,
        })?;
        if manifest_bytes.len() > MAX_MANIFEST_BYTES {
            return Err(Sm75Error::Loader(format!(
                ".sm75pack manifest ({} B) exceeds reserved 1 MiB header capacity ({MAX_MANIFEST_BYTES} B)",
                manifest_bytes.len()
            )));
        }

        let (flags, payload_checksum_sha256) = match self.payload_hasher {
            Some(hasher) => (
                (if self.repacked {
                    SM75PACK_FLAG_REPACKED_SM75
                } else {
                    0
                }) | SM75PACK_FLAG_HAS_PAYLOAD_SHA256,
                hasher.finalize(),
            ),
            None => (
                if self.repacked {
                    SM75PACK_FLAG_REPACKED_SM75
                } else {
                    0
                },
                [0u8; 32],
            ),
        };

        let mut header = Sm75PackHeader {
            format_version: SM75PACK_FORMAT_VERSION,
            flags,
            tp_rank: self.tp_rank,
            tp_size: self.topology.tp,
            ep_size: self.topology.ep,
            dcp_size: self.topology.dcp,
            fingerprint_sha256: self.fingerprint_sha256,
            manifest_offset: SM75PACK_HEADER_BYTES as u64,
            manifest_len: manifest_bytes.len() as u64,
            payload_offset: SM75PACK_RESERVED_HEADER_BYTES as u64,
            payload_len: self.payload_cursor,
            payload_checksum_sha256,
            header_checksum_sha256: [0u8; 32],
        };

        let mut csum = Sha256::new();
        csum.update(&header.encode_prefix_160());
        csum.update(&manifest_bytes);
        header.header_checksum_sha256 = csum.finalize();

        file.seek(SeekFrom::Start(0))?;
        file.write_all(&header.encode())?;
        file.write_all(&manifest_bytes)?;
        file.sync_data()?;
        Ok(header)
    }
}

/// Convenience facade delegating directly to `StreamingSm75PackWriter` (zero full-pack RAM buffer).
pub struct Sm75PackWriter;

impl Sm75PackWriter {
    pub fn write_to_file(
        path: impl AsRef<Path>,
        tp_rank: u32,
        topology: ParallelTopology,
        fingerprint_sha256: [u8; 32],
        repacked: bool,
        tensors: &[PackTensorInput<'_>],
    ) -> Result<u64> {
        Self::write_to_file_with_options(
            path,
            tp_rank,
            topology,
            fingerprint_sha256,
            repacked,
            false,
            tensors,
        )
    }

    pub fn write_to_file_with_options(
        path: impl AsRef<Path>,
        tp_rank: u32,
        topology: ParallelTopology,
        fingerprint_sha256: [u8; 32],
        repacked: bool,
        compute_payload_checksum: bool,
        tensors: &[PackTensorInput<'_>],
    ) -> Result<u64> {
        let mut writer = StreamingSm75PackWriter::create(
            path,
            tp_rank,
            topology,
            fingerprint_sha256,
            repacked,
        )?
        .with_payload_checksum(compute_payload_checksum)?;
        for t in tensors {
            writer.write_tensor(t)?;
        }
        let header = writer.finish()?;
        header
            .total_file_bytes()
            .ok_or_else(|| Sm75Error::Loader(".sm75pack total size overflow".to_string()))
    }
}

#[cfg(unix)]
fn file_read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        match file.read_at(buf, offset) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "failed to fill buffer via pread",
                ));
            }
            Ok(n) => {
                let tmp = buf;
                buf = &mut tmp[n..];
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "pread file offset overflow",
                    )
                })?;
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(windows)]
fn file_read_exact_at(
    file: &File,
    io_lock: &std::sync::Mutex<()>,
    mut buf: &mut [u8],
    mut offset: u64,
) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let _guard = io_lock
        .lock()
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::Other, "pack io lock poisoned"))?;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "failed to fill buffer via seek_read",
                ));
            }
            Ok(n) => {
                let tmp = buf;
                buf = &mut tmp[n..];
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "seek_read file offset overflow",
                    )
                })?;
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn file_read_exact_at(_file: &File, _buf: &mut [u8], _offset: u64) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "positional read_at is unsupported on this platform",
    ))
}

enum PackBacking {
    File {
        file: File,
        #[cfg(windows)]
        io_lock: std::sync::Mutex<()>,
    },
    Mmap(Mmap),
    Owned(Vec<u8>),
}

fn validate_header_bounds(header: &Sm75PackHeader, total_len: u64) -> Result<(u64, u64)> {
    if total_len < SM75PACK_RESERVED_HEADER_BYTES as u64 {
        return Err(Sm75Error::Loader(format!(
            ".sm75pack file truncated ({total_len} < {SM75PACK_RESERVED_HEADER_BYTES} reserved header bytes)"
        )));
    }
    if header.manifest_offset != SM75PACK_HEADER_BYTES as u64 {
        return Err(Sm75Error::Loader(format!(
            ".sm75pack invalid manifest_offset={} (expected {SM75PACK_HEADER_BYTES})",
            header.manifest_offset
        )));
    }
    if header.manifest_len == 0 || header.manifest_len > MAX_MANIFEST_BYTES as u64 {
        return Err(Sm75Error::Loader(format!(
            ".sm75pack invalid manifest_len={} (allowed 1..={MAX_MANIFEST_BYTES})",
            header.manifest_len
        )));
    }
    let m_end = header
        .manifest_offset
        .checked_add(header.manifest_len)
        .ok_or_else(|| Sm75Error::Loader(".sm75pack manifest offset overflow".to_string()))?;
    if header.payload_offset < SM75PACK_RESERVED_HEADER_BYTES as u64
        || header.payload_offset % (SM75PACK_SECTION_ALIGN as u64) != 0
    {
        return Err(Sm75Error::Loader(format!(
            ".sm75pack invalid payload_offset={} (must be >= {SM75PACK_RESERVED_HEADER_BYTES} and {SM75PACK_SECTION_ALIGN}-byte aligned)",
            header.payload_offset
        )));
    }
    let p_end = header
        .payload_offset
        .checked_add(header.payload_len)
        .ok_or_else(|| Sm75Error::Loader(".sm75pack payload offset overflow".to_string()))?;
    if m_end > header.payload_offset || m_end > total_len || p_end > total_len {
        return Err(Sm75Error::Loader(
            ".sm75pack section bounds corrupt or truncated".to_string(),
        ));
    }
    Ok((m_end, p_end))
}

fn validate_manifest_entries(
    entries: &[Sm75PackEntry],
    payload_len: u64,
) -> Result<HashMap<String, usize>> {
    let mut index = HashMap::with_capacity(entries.len());
    let mut ranges: Vec<(u64, u64, usize)> = Vec::with_capacity(entries.len());
    for (i, entry) in entries.iter().enumerate() {
        if entry.payload_offset % (SM75PACK_PAYLOAD_ALIGN as u64) != 0 {
            return Err(Sm75Error::Loader(format!(
                ".sm75pack entry '{}' offset {} is not {SM75PACK_PAYLOAD_ALIGN}-byte aligned",
                entry.name, entry.payload_offset
            )));
        }
        let end = entry
            .payload_offset
            .checked_add(entry.payload_len)
            .ok_or_else(|| Sm75Error::Loader("pack entry overflow".to_string()))?;
        if end > payload_len {
            return Err(Sm75Error::Loader(format!(
                ".sm75pack entry '{}' exceeds payload_len ({end} > {payload_len})",
                entry.name
            )));
        }
        if index.insert(entry.name.clone(), i).is_some() {
            return Err(Sm75Error::Loader(format!(
                ".sm75pack manifest contains duplicate entry '{}'",
                entry.name
            )));
        }
        if entry.payload_len > 0 {
            ranges.push((entry.payload_offset, end, i));
        }
    }
    ranges.sort_unstable_by_key(|&(start, _, _)| start);
    for pair in ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(Sm75Error::Loader(format!(
                ".sm75pack entries '{}' and '{}' overlap in payload",
                entries[pair[0].2].name, entries[pair[1].2].name
            )));
        }
    }
    Ok(index)
}

fn verify_header_checksum_and_expectations(
    header: &Sm75PackHeader,
    header_prefix_160: &[u8],
    manifest_bytes: &[u8],
    expected_fingerprint: Option<[u8; 32]>,
    expected_rank: Option<u32>,
    expected_topology: Option<ParallelTopology>,
) -> Result<Sm75PackManifest> {
    let mut csum = Sha256::new();
    csum.update(header_prefix_160);
    csum.update(manifest_bytes);
    let computed = csum.finalize();
    if computed != header.header_checksum_sha256 {
        return Err(Sm75Error::Loader(
            ".sm75pack header/manifest SHA-256 checksum mismatch".to_string(),
        ));
    }
    if let Some(rank) = expected_rank {
        if header.tp_rank != rank {
            return Err(Sm75Error::Loader(format!(
                ".sm75pack rank mismatch: cache={}(tp={}, ep={}, dcp={}) vs expected rank={rank}",
                header.tp_rank, header.tp_size, header.ep_size, header.dcp_size
            )));
        }
    }
    if let Some(topo) = expected_topology {
        if header.tp_size != topo.tp || header.ep_size != topo.ep || header.dcp_size != topo.dcp {
            return Err(Sm75Error::Loader(format!(
                ".sm75pack topology mismatch: cache=(rank={}, tp={}, ep={}, dcp={}) vs runtime=(tp={}, ep={}, dcp={})",
                header.tp_rank,
                header.tp_size,
                header.ep_size,
                header.dcp_size,
                topo.tp,
                topo.ep,
                topo.dcp,
            )));
        }
    }
    if let Some(expected_fp) = expected_fingerprint {
        if header.fingerprint_sha256 != expected_fp {
            return Err(Sm75Error::Loader(format!(
                ".sm75pack stale fingerprint: cache={} vs expected={}",
                sha256_hex(&header.fingerprint_sha256),
                sha256_hex(&expected_fp)
            )));
        }
    }
    serde_json::from_slice(manifest_bytes).map_err(Sm75Error::from)
}

fn read_and_validate_header_from_file(
    file: &mut File,
    expected_fingerprint: Option<[u8; 32]>,
    expected_rank: Option<u32>,
    expected_topology: Option<ParallelTopology>,
) -> Result<(Sm75PackHeader, Sm75PackManifest, HashMap<String, usize>, u64)> {
    let file_len = file.metadata()?.len();
    file.seek(SeekFrom::Start(0))?;
    let mut header_buf = [0u8; SM75PACK_HEADER_BYTES];
    file.read_exact(&mut header_buf).map_err(|e| {
        Sm75Error::Loader(format!(".sm75pack header read failed or truncated: {e}"))
    })?;
    let header = Sm75PackHeader::decode(&header_buf)?;
    let _ = validate_header_bounds(&header, file_len)?;

    let mut manifest_bytes = vec![0u8; header.manifest_len as usize];
    file.read_exact(&mut manifest_bytes).map_err(|e| {
        Sm75Error::Loader(format!(".sm75pack manifest read failed or truncated: {e}"))
    })?;

    let manifest = verify_header_checksum_and_expectations(
        &header,
        &header_buf[0..HEADER_PREFIX_BYTES],
        &manifest_bytes,
        expected_fingerprint,
        expected_rank,
        expected_topology,
    )?;
    let index = validate_manifest_entries(&manifest.entries, header.payload_len)?;
    Ok((header, manifest, index, file_len))
}

/// Validated `.sm75pack` v2 cache reader supporting zero-tensor-read header checks
/// (`validate_pack_header`) and concurrent positional `pread` access.
pub struct Sm75PackReader {
    backing: PackBacking,
    header: Sm75PackHeader,
    entries: Vec<Sm75PackEntry>,
    index: HashMap<String, usize>,
    file_len: u64,
}

impl std::fmt::Debug for Sm75PackReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sm75PackReader")
            .field("format_version", &self.header.format_version)
            .field("tp_rank", &self.header.tp_rank)
            .field("entries", &self.entries.len())
            .field("payload_len", &self.header.payload_len)
            .field("file_len", &self.file_len)
            .finish()
    }
}

impl Sm75PackReader {
    /// Fast read-only header & manifest validation with zero tensor payload reads
    /// (millisecond-scale, suitable for `sm75-rt plan`).
    pub fn validate_pack_header(
        path: impl AsRef<Path>,
        expected_fingerprint: Option<[u8; 32]>,
        expected_rank: Option<u32>,
        expected_topology: Option<ParallelTopology>,
    ) -> Result<(Sm75PackHeader, Sm75PackManifest)> {
        let path_ref = path.as_ref();
        let mut file = File::open(path_ref).map_err(|e| {
            Sm75Error::Loader(format!("failed to open .sm75pack {}: {e}", path_ref.display()))
        })?;
        let (header, manifest, _index, _file_len) = read_and_validate_header_from_file(
            &mut file,
            expected_fingerprint,
            expected_rank,
            expected_topology,
        )?;
        Ok((header, manifest))
    }

    /// Open and validate a `.sm75pack` v2 file using positional `pread` backing
    /// (does not eagerly mmap the payload into virtual address space).
    pub fn open_and_validate(
        path: impl AsRef<Path>,
        expected_fingerprint: [u8; 32],
        expected_rank: u32,
        expected_topology: ParallelTopology,
    ) -> Result<Self> {
        let path_ref = path.as_ref();
        let mut file = File::open(path_ref).map_err(|e| {
            Sm75Error::Loader(format!("failed to open .sm75pack {}: {e}", path_ref.display()))
        })?;
        let (header, manifest, index, file_len) = read_and_validate_header_from_file(
            &mut file,
            Some(expected_fingerprint),
            Some(expected_rank),
            Some(expected_topology),
        )?;
        Ok(Self {
            backing: PackBacking::File {
                file,
                #[cfg(windows)]
                io_lock: std::sync::Mutex::new(()),
            },
            header,
            entries: manifest.entries,
            index,
            file_len,
        })
    }

    /// Open and validate header/manifest checksum without asserting external topology/fingerprint.
    pub fn open_readonly(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let mut file = File::open(path_ref).map_err(|e| {
            Sm75Error::Loader(format!("failed to open .sm75pack {}: {e}", path_ref.display()))
        })?;
        let (header, manifest, index, file_len) =
            read_and_validate_header_from_file(&mut file, None, None, None)?;
        Ok(Self {
            backing: PackBacking::File {
                file,
                #[cfg(windows)]
                io_lock: std::sync::Mutex::new(()),
            },
            header,
            entries: manifest.entries,
            index,
            file_len,
        })
    }

    /// Open and validate a `.sm75pack` v2 file backed by read-only `mmap`
    /// (for callers requiring zero-copy `&[u8]` slices via `tensor_bytes`).
    pub fn open_mmap_and_validate(
        path: impl AsRef<Path>,
        expected_fingerprint: [u8; 32],
        expected_rank: u32,
        expected_topology: ParallelTopology,
    ) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref).map_err(|e| {
            Sm75Error::Loader(format!("failed to open .sm75pack {}: {e}", path_ref.display()))
        })?;
        // SAFETY: Immutable read-only cache artifact.
        let mmap = unsafe { MmapOptions::new().map(&file) }.map_err(|e| {
            Sm75Error::Loader(format!("mmap failed for {}: {e}", path_ref.display()))
        })?;
        Self::parse_slice_and_validate(
            PackBacking::Mmap(mmap),
            expected_fingerprint,
            expected_rank,
            expected_topology,
        )
    }

    pub fn from_bytes_and_validate(
        bytes: Vec<u8>,
        expected_fingerprint: [u8; 32],
        expected_rank: u32,
        expected_topology: ParallelTopology,
    ) -> Result<Self> {
        Self::parse_slice_and_validate(
            PackBacking::Owned(bytes),
            expected_fingerprint,
            expected_rank,
            expected_topology,
        )
    }

    fn parse_slice_and_validate(
        backing: PackBacking,
        expected_fingerprint: [u8; 32],
        expected_rank: u32,
        expected_topology: ParallelTopology,
    ) -> Result<Self> {
        let raw = match &backing {
            PackBacking::Mmap(m) => m.as_ref(),
            PackBacking::Owned(v) => v.as_slice(),
            PackBacking::File { .. } => {
                return Err(Sm75Error::Internal(
                    "parse_slice_and_validate called with file backing".to_string(),
                ));
            }
        };
        let header = Sm75PackHeader::decode(raw)?;
        let (m_end, _p_end) = validate_header_bounds(&header, raw.len() as u64)?;
        let m_start = header.manifest_offset as usize;
        let m_end = m_end as usize;
        let manifest = verify_header_checksum_and_expectations(
            &header,
            &raw[0..HEADER_PREFIX_BYTES],
            &raw[m_start..m_end],
            Some(expected_fingerprint),
            Some(expected_rank),
            Some(expected_topology),
        )?;
        let index = validate_manifest_entries(&manifest.entries, header.payload_len)?;
        let file_len = raw.len() as u64;
        Ok(Self {
            backing,
            header,
            entries: manifest.entries,
            index,
            file_len,
        })
    }

    pub fn header(&self) -> &Sm75PackHeader {
        &self.header
    }

    pub fn entries(&self) -> &[Sm75PackEntry] {
        &self.entries
    }

    pub fn entry(&self, name: &str) -> Option<&Sm75PackEntry> {
        let &idx = self.index.get(name)?;
        self.entries.get(idx)
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    pub fn is_file_backed(&self) -> bool {
        matches!(self.backing, PackBacking::File { .. })
    }

    /// Absolute file byte offset for a manifest entry.
    pub fn entry_file_offset(&self, entry: &Sm75PackEntry) -> Result<u64> {
        self.header
            .payload_offset
            .checked_add(entry.payload_offset)
            .ok_or_else(|| Sm75Error::Loader("pack entry file offset overflow".to_string()))
    }

    /// Zero-copy slice for `open_mmap_and_validate` / `from_bytes_and_validate` readers.
    /// Returns `None` for positional `pread`-backed readers opened with `open_and_validate`;
    /// use `read_entry_at`, `read_tensor_into`, or `read_tensor_to_vec` instead.
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let entry = self.entry(name)?;
        let start = self.header.payload_offset.checked_add(entry.payload_offset)? as usize;
        let end = start.checked_add(entry.payload_len as usize)?;
        match &self.backing {
            PackBacking::Mmap(m) => m.as_ref().get(start..end),
            PackBacking::Owned(v) => v.get(start..end),
            PackBacking::File { .. } => None,
        }
    }

    /// Thread-safe positional read (`pread` on Unix) of `[file_offset, file_offset + dst.len())`.
    pub fn read_range_at(&self, file_offset: u64, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = file_offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| Sm75Error::Loader(".sm75pack read range overflow".to_string()))?;
        if end > self.file_len {
            return Err(Sm75Error::Loader(format!(
                ".sm75pack read range [{file_offset}..{end}) exceeds file_len {}",
                self.file_len
            )));
        }
        match &self.backing {
            PackBacking::File {
                file,
                #[cfg(windows)]
                io_lock,
            } => {
                #[cfg(windows)]
                let res = file_read_exact_at(file, io_lock, dst, file_offset);
                #[cfg(not(windows))]
                let res = file_read_exact_at(file, dst, file_offset);
                res.map_err(|e| {
                    Sm75Error::Loader(format!(
                        ".sm75pack pread failed at offset {file_offset} ({} B): {e}",
                        dst.len()
                    ))
                })
            }
            PackBacking::Mmap(m) => {
                dst.copy_from_slice(&m.as_ref()[file_offset as usize..end as usize]);
                Ok(())
            }
            PackBacking::Owned(v) => {
                dst.copy_from_slice(&v[file_offset as usize..end as usize]);
                Ok(())
            }
        }
    }

    /// Read an entire manifest entry into `dst` (must match `entry.payload_len`).
    pub fn read_entry_at(&self, entry: &Sm75PackEntry, dst: &mut [u8]) -> Result<()> {
        if dst.len() as u64 != entry.payload_len {
            return Err(Sm75Error::Loader(format!(
                ".sm75pack entry '{}' length mismatch: dst={} B vs entry={} B",
                entry.name,
                dst.len(),
                entry.payload_len
            )));
        }
        let offset = self.entry_file_offset(entry)?;
        self.read_range_at(offset, dst)
    }

    /// Read a named tensor into `dst` (must match `entry.payload_len`).
    pub fn read_tensor_into(&self, name: &str, dst: &mut [u8]) -> Result<()> {
        let entry = self
            .entry(name)
            .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing entry '{name}'")))?;
        self.read_entry_at(entry, dst)
    }

    /// Read a sub-range of a named tensor starting at `rel_offset` into `dst`.
    /// Returns the exact number of bytes read.
    pub fn read_tensor_range_into(
        &self,
        name: &str,
        rel_offset: u64,
        dst: &mut [u8],
    ) -> Result<usize> {
        let entry = self
            .entry(name)
            .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing entry '{name}'")))?;
        if rel_offset > entry.payload_len {
            return Err(Sm75Error::Loader(format!(
                ".sm75pack entry '{name}' rel_offset {rel_offset} exceeds len {}",
                entry.payload_len
            )));
        }
        let avail = entry.payload_len - rel_offset;
        let take = avail.min(dst.len() as u64) as usize;
        if take == 0 {
            return Ok(0);
        }
        let file_offset = self
            .entry_file_offset(entry)?
            .checked_add(rel_offset)
            .ok_or_else(|| Sm75Error::Loader(".sm75pack range offset overflow".to_string()))?;
        self.read_range_at(file_offset, &mut dst[..take])?;
        Ok(take)
    }

    /// Allocate and read a full named tensor into a `Vec<u8>`.
    pub fn read_tensor_to_vec(&self, name: &str) -> Result<Vec<u8>> {
        let entry = self
            .entry(name)
            .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing entry '{name}'")))?;
        let mut out = vec![0u8; entry.payload_len as usize];
        self.read_entry_at(entry, &mut out)?;
        Ok(out)
    }

    /// Verify the optional payload SHA-256 digest by streaming in `8 MiB` chunks.
    /// Returns `Ok(())` immediately if `SM75PACK_FLAG_HAS_PAYLOAD_SHA256` is unset.
    pub fn verify_payload_checksum(&self) -> Result<()> {
        if !self.header.has_payload_checksum() {
            return Ok(());
        }
        let mut hasher = Sha256::new();
        let mut remaining = self.header.payload_len;
        let mut offset = self.header.payload_offset;
        let buf_len = (remaining as usize).min(PAYLOAD_VERIFY_CHUNK_BYTES);
        let mut buf = vec![0u8; buf_len];
        while remaining > 0 {
            let take = (remaining as usize).min(buf.len());
            self.read_range_at(offset, &mut buf[..take])?;
            hasher.update(&buf[..take]);
            offset = offset
                .checked_add(take as u64)
                .ok_or_else(|| Sm75Error::Loader(".sm75pack verify offset overflow".to_string()))?;
            remaining -= take as u64;
        }
        let computed = hasher.finalize();
        if computed != self.header.payload_checksum_sha256 {
            return Err(Sm75Error::Loader(format!(
                ".sm75pack payload SHA-256 mismatch: computed={} vs header={}",
                sha256_hex(&computed),
                sha256_hex(&self.header.payload_checksum_sha256)
            )));
        }
        Ok(())
    }

    /// Advise the OS kernel that sequential reads over the payload region are expected.
    pub fn advise_sequential(&self) {
        match &self.backing {
            PackBacking::File { file, .. } => {
                #[cfg(all(
                    target_os = "linux",
                    target_pointer_width = "64",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                {
                    if self.header.payload_len > 0
                        && self.header.payload_offset <= i64::MAX as u64
                        && self.header.payload_len <= i64::MAX as u64
                    {
                        use std::os::unix::io::AsRawFd;
                        unsafe {
                            let _ = posix_fadvise(
                                file.as_raw_fd(),
                                self.header.payload_offset as i64,
                                self.header.payload_len as i64,
                                POSIX_FADV_SEQUENTIAL,
                            );
                        }
                    }
                }
                #[cfg(not(all(
                    target_os = "linux",
                    target_pointer_width = "64",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                )))]
                let _ = file;
            }
            PackBacking::Mmap(m) => {
                #[cfg(unix)]
                let _ = m.advise(memmap2::Advice::Sequential);
                #[cfg(not(unix))]
                let _ = m;
            }
            PackBacking::Owned(_) => {}
        }
    }

    /// Hint the OS kernel to drop page-cache pages covering `[file_offset, file_offset + len)`.
    #[allow(unused_variables)]
    pub fn advise_dontneed_range(&self, file_offset: u64, len: u64) {
        #[cfg(all(
            target_os = "linux",
            target_pointer_width = "64",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        if len > 0 {
            const PAGE_U64: u64 = 4096;
            let start = file_offset & !(PAGE_U64 - 1);
            let Some(end_raw) = file_offset.checked_add(len) else {
                return;
            };
            let end = end_raw.min(self.file_len);
            if end <= start {
                return;
            }
            let adv_len = end - start;
            match &self.backing {
                PackBacking::File { file, .. } => {
                    if start <= i64::MAX as u64 && adv_len <= i64::MAX as u64 {
                        use std::os::unix::io::AsRawFd;
                        unsafe {
                            let _ = posix_fadvise(
                                file.as_raw_fd(),
                                start as i64,
                                adv_len as i64,
                                POSIX_FADV_DONTNEED,
                            );
                        }
                    }
                }
                PackBacking::Mmap(m) => {
                    extern "C" {
                        fn madvise(
                            addr: *mut std::ffi::c_void,
                            length: usize,
                            advice: std::ffi::c_int,
                        ) -> std::ffi::c_int;
                    }
                    const MADV_DONTNEED: std::ffi::c_int = 4;
                    let s = start as usize;
                    let e = (end as usize).min(m.len());
                    if e > s {
                        unsafe {
                            let ptr = m.as_ptr().add(s) as *mut std::ffi::c_void;
                            let _ = madvise(ptr, e - s, MADV_DONTNEED);
                        }
                    }
                }
                PackBacking::Owned(_) => {}
            }
        }
    }

    /// Drop page-cache pages for the entire payload region (best-effort kernel hint).
    pub fn advise_dontneed_payload(&self) {
        self.advise_dontneed_range(self.header.payload_offset, self.header.payload_len);
    }
}
