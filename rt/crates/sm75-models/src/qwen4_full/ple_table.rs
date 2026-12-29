use super::*;

/* ========================================================================= */
/* 1. Shared Single-Copy Host PLE N-gram Disk Table (Zero-Alloc memmap2)     */
/* ========================================================================= */

/// Backing store for Layer-1 Qwen4 PLE/Engram N-gram shards:
/// - `ResidentRam`: 1× single-process contiguous per-shard `Vec<u8>` (~19.1 GiB total across all TP ranks),
///   eliminating 16 random NVMe page faults per decode token (~3 us vs ~5.5 ms!).
/// - `MmapFallback`: zero-extra-RAM lazy `memmap2` (`MADV_RANDOM`) for low-RAM hosts (< 24 GiB available).
pub(super) enum PleShardBacking {
    ResidentRam {
        shards: Vec<Vec<u8>>,
        dtypes: Vec<SafeDType>,
    },
    MmapFallback {
        inspector: RealCheckpointInspector,
        views: Vec<(usize, usize, usize, SafeDType)>,
    },
}

/// Shared single-copy host table for Layer-1 Qwen4 PLE/Engram N-gram embeddings
/// (`layers.1.ple.ple_embedding.ngram_embedding.shard_0..127`, shared across all GPU ranks via `Arc`).
pub struct RealPleDiskTable {
    backing: PleShardBacking,
    shard_names: Vec<String>,
    shard_row_starts: Vec<u64>,
    shard_luts: Vec<[u16; 256]>,
    total_rows: u64,
    total_bytes: u64,
    head_dim: usize,
    num_heads: usize,
    layer_multipliers: [i64; 3],
    ngram_heads_offsets: Vec<i64>,
    ngram_heads_vocab_sizes: Vec<i64>,
    eos_token_id: i64,
}

impl std::fmt::Debug for RealPleDiskTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RealPleDiskTable")
            .field("resident_ram", &matches!(self.backing, PleShardBacking::ResidentRam { .. }))
            .field("shard_count", &self.shard_names.len())
            .field("total_rows", &self.total_rows)
            .field("total_mib", &(self.total_bytes / (1024 * 1024)))
            .field("num_heads", &self.num_heads)
            .field("head_dim", &self.head_dim)
            .field("eos_token_id", &self.eos_token_id)
            .finish()
    }
}

pub(super) fn host_available_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
        let mut avail_kb: Option<u64> = None;
        let mut free_kb: u64 = 0;
        let mut cached_kb: u64 = 0;
        for line in txt.lines() {
            let mut parts = line.split_whitespace();
            let Some(key) = parts.next() else { continue };
            let Some(val) = parts.next().and_then(|v| v.parse::<u64>().ok()) else { continue };
            match key {
                "MemAvailable:" => avail_kb = Some(val),
                "MemFree:" => free_kb = val,
                "Cached:" => cached_kb = val,
                _ => {}
            }
        }
        return Some(avail_kb.unwrap_or(free_kb + cached_kb) * 1024);
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

pub(super) fn read_i64_vec(inspector: &RealCheckpointInspector, name: &str) -> Result<Vec<i64>> {
    let (raw, meta) = inspector.read_tensor_bytes(name)?;
    match meta.dtype {
        SafeDType::I64 => Ok(raw
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect()),
        SafeDType::I32 => Ok(raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
            .collect()),
        SafeDType::U32 => Ok(raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
            .collect()),
        other => Err(Sm75Error::Loader(format!(
            "PLE metadata tensor '{name}' has dtype {:?}, expected I64/I32/U32",
            other
        ))),
    }
}

pub(super) fn read_scalar_f32(inspector: &RealCheckpointInspector, name: &str) -> Result<f32> {
    let (vals, _) = inspector.read_tensor_as_f32(name)?;
    vals.first()
        .copied()
        .ok_or_else(|| Sm75Error::Loader(format!("scalar tensor '{name}' is empty")))
}

pub(super) fn build_scaled_fp8_f16_lut(scale: f32) -> [u16; 256] {
    let mut lut = [0u16; 256];
    for b in 0..256usize {
        let v = fp8_e4m3fn_to_f32(b as u8) * scale;
        lut[b] = f32_to_f16_bits_clamped(v);
    }
    lut
}

pub(super) fn parse_ple_shard_index(name: &str) -> Option<usize> {
    let after = name.split("ngram_embedding.shard_").nth(1)?;
    let num_str = after.strip_suffix(".weight")?;
    num_str.parse::<usize>().ok()
}

pub(super) fn parse_eos_token_id_value(v: &serde_json::Value) -> Option<i64> {
    if let Some(id) = v.as_i64() {
        return Some(id);
    }
    if let Some(arr) = v.as_array() {
        for item in arr {
            if let Some(id) = item.as_i64() {
                return Some(id);
            }
        }
    }
    None
}

/// Read `eos_token_id` from checkpoint `config.json` (checking `text_config.eos_token_id` first
/// for multimodal checkpoints, then top-level `eos_token_id`; supports both integer and array
/// `[248046, ...]`), falling back to `DEFAULT_PLE_PAD_TOKEN_ID` (`248_046` = `<|im_end|>`).
pub(super) fn read_ple_eos_token_id(model_dir: &Path) -> i64 {
    let fallback = DEFAULT_PLE_PAD_TOKEN_ID as i64;
    let dir = if model_dir.is_file() {
        model_dir.parent().unwrap_or(model_dir)
    } else {
        model_dir
    };
    let cfg_path = dir.join("config.json");
    let Ok(raw) = std::fs::read_to_string(&cfg_path) else {
        return fallback;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return fallback;
    };
    if let Some(tc) = val.get("text_config") {
        if let Some(id) = tc.get("eos_token_id").and_then(parse_eos_token_id_value) {
            return id;
        }
    }
    if let Some(id) = val.get("eos_token_id").and_then(parse_eos_token_id_value) {
        return id;
    }
    fallback
}

impl RealPleDiskTable {
    /// Open the Layer-1 PLE/Engram N-gram table lazily from a Qwen4 Safetensors directory.
    /// Pre-resolves direct O(1) shard byte offsets for zero-allocation steady-state lookups.
    pub fn open(model_dir: impl AsRef<Path>) -> Result<Arc<Self>> {
        let inspector = RealCheckpointInspector::open(model_dir)?;
        let eos_token_id = read_ple_eos_token_id(inspector.model_dir());
        let det = inspector.detect_model_arch();
        let ple_layer = det.ple_layer_index.unwrap_or(QWEN4_PLE_LAYER_IDX);
        let lp = det.lm_prefix;
        let ple_prefix = format!("{lp}layers.{ple_layer}.ple.");

        // Collect and NUMERICALLY sort `ngram_embedding.shard_0..N.weight` (never lexicographic!).
        let mut indexed_shards: Vec<(usize, String)> = inspector
            .tensor_names()
            .filter(|n| {
                n.starts_with(&ple_prefix)
                    && n.contains("ngram_embedding.shard_")
                    && n.ends_with(".weight")
            })
            .filter_map(|n| parse_ple_shard_index(n).map(|idx| (idx, n.to_string())))
            .collect();
        if indexed_shards.is_empty() {
            return Err(Sm75Error::Loader(format!(
                "no PLE ngram_embedding shards found under prefix '{ple_prefix}'"
            )));
        }
        indexed_shards.sort_by_key(|(idx, _)| *idx);

        // Resolve metadata tensors (supporting both `ple_embedding.*` and `ple_embedding.ngram_embedding.*`).
        let mult_name = inspector
            .resolve_first_present(&[
                &format!("{ple_prefix}ple_embedding.layer_multipliers"),
                &format!("{ple_prefix}ple_embedding.ngram_embedding.layer_multipliers"),
                &format!("{ple_prefix}layer_multipliers"),
            ])
            .ok_or_else(|| {
                Sm75Error::Loader(format!("missing PLE layer_multipliers under '{ple_prefix}'"))
            })?;
        let off_name = inspector
            .resolve_first_present(&[
                &format!("{ple_prefix}ple_embedding.ngram_heads_offsets"),
                &format!("{ple_prefix}ple_embedding.ngram_embedding.ngram_heads_offsets"),
                &format!("{ple_prefix}ngram_heads_offsets"),
            ])
            .ok_or_else(|| {
                Sm75Error::Loader(format!(
                    "missing PLE ngram_heads_offsets under '{ple_prefix}'"
                ))
            })?;
        let size_name = inspector
            .resolve_first_present(&[
                &format!("{ple_prefix}ple_embedding.ngram_heads_vocab_sizes"),
                &format!("{ple_prefix}ple_embedding.ngram_embedding.ngram_heads_vocab_sizes"),
                &format!("{ple_prefix}ngram_heads_vocab_sizes"),
            ])
            .ok_or_else(|| {
                Sm75Error::Loader(format!(
                    "missing PLE ngram_heads_vocab_sizes under '{ple_prefix}'"
                ))
            })?;

        let mult_vec = read_i64_vec(&inspector, &mult_name)?;
        if mult_vec.len() < 3 {
            return Err(Sm75Error::Loader(format!(
                "PLE '{mult_name}' expected >= 3 multipliers, got {}",
                mult_vec.len()
            )));
        }
        let layer_multipliers = [mult_vec[0], mult_vec[1], mult_vec[2]];
        let ngram_heads_offsets = read_i64_vec(&inspector, &off_name)?;
        let ngram_heads_vocab_sizes = read_i64_vec(&inspector, &size_name)?;
        if ngram_heads_offsets.is_empty()
            || ngram_heads_offsets.len() != ngram_heads_vocab_sizes.len()
        {
            return Err(Sm75Error::Loader(format!(
                "PLE offsets ({}) and vocab_sizes ({}) mismatch",
                ngram_heads_offsets.len(),
                ngram_heads_vocab_sizes.len()
            )));
        }
        let num_heads = ngram_heads_offsets.len();

        let global_scale_name = inspector.resolve_first_present(&[
            &format!("{ple_prefix}ple_embedding.ngram_embedding.weight_scale"),
            &format!("{ple_prefix}ple_embedding.weight_scale"),
            &format!("{ple_prefix}ple_embedding.ngram_embedding.weight_scale_inv"),
        ]);
        let global_scale = match global_scale_name {
            Some(ref sname) => Some(read_scalar_f32(&inspector, sname)?),
            None => None,
        };

        let t_open = Instant::now();
        let mut shard_names = Vec::with_capacity(indexed_shards.len());
        let mut shard_views = Vec::with_capacity(indexed_shards.len());
        let mut shard_row_starts = Vec::with_capacity(indexed_shards.len());
        let mut shard_luts = Vec::with_capacity(indexed_shards.len());
        let mut total_rows = 0u64;
        let mut total_bytes = 0u64;
        let mut head_dim = 0usize;

        for (_sidx, name) in indexed_shards {
            let meta = inspector.tensor_meta(&name).ok_or_else(|| {
                Sm75Error::Loader(format!("missing metadata for PLE shard '{name}'"))
            })?;
            if meta.shape.len() != 2 || meta.shape[0] == 0 || meta.shape[1] == 0 {
                return Err(Sm75Error::Loader(format!(
                    "unexpected PLE shard '{name}' shape {:?}",
                    meta.shape
                )));
            }
            if head_dim == 0 {
                head_dim = meta.shape[1];
            } else if meta.shape[1] != head_dim {
                return Err(Sm75Error::Loader(format!(
                    "PLE shard '{name}' dim {} != expected {head_dim}",
                    meta.shape[1]
                )));
            }
            let per_shard_scale_name = name.replace(".weight", ".weight_scale");
            let scale = if inspector.has_tensor(&per_shard_scale_name) {
                read_scalar_f32(&inspector, &per_shard_scale_name)?
            } else {
                global_scale.unwrap_or(1.0f32)
            };

            let view = inspector.resolve_shard_view(&name)?;
            total_bytes = total_bytes.saturating_add(view.2 as u64);
            shard_row_starts.push(total_rows);
            total_rows = total_rows.saturating_add(meta.shape[0] as u64);
            shard_names.push(name);
            shard_views.push(view);
            shard_luts.push(build_scaled_fp8_f16_lut(scale));
        }

        // Choose ResidentRam vs MmapFallback via `SM75_PLE_RAM_MODE=auto|ram|mmap` (default `auto`).
        // Loading 1× copy (~19.1 GiB) into resident RAM eliminates 16 random NVMe page faults/token
        // (dropping C=1 decode gap from +5.5ms, C=4 from +17ms, and DFlash2 from +40ms down to ~3us!).
        let ram_mode = std::env::var("SM75_PLE_RAM_MODE")
            .unwrap_or_else(|_| "auto".to_string())
            .to_ascii_lowercase();
        let avail_ram = host_available_ram_bytes();
        let ram_headroom: u64 = 4 * 1024 * 1024 * 1024;
        let load_into_ram = match ram_mode.as_str() {
            "ram" | "1" | "true" | "on" => true,
            "mmap" | "0" | "false" | "off" => false,
            _ => {
                total_bytes <= 128 * 1024 * 1024
                    || avail_ram.is_some_and(|avail| avail >= total_bytes.saturating_add(ram_headroom))
            }
        };

        let backing = if load_into_ram {
            let unique_files: HashSet<usize> = shard_views.iter().map(|v| v.0).collect();
            for fidx in unique_files {
                inspector.advise_sequential_shard(fidx);
            }
            let dtypes: Vec<SafeDType> = shard_views.iter().map(|v| v.3).collect();
            let shards: Result<Vec<Vec<u8>>> = shard_views
                .par_iter()
                .enumerate()
                .map(|(idx, &(file_idx, base_off, byte_len, _))| {
                    let src = inspector.shard_bytes_at(file_idx, base_off, byte_len);
                    if src.len() < byte_len {
                        return Err(Sm75Error::Loader(format!(
                            "PLE shard '{}' short mmap slice {} < {byte_len} B during RAM load",
                            shard_names[idx],
                            src.len()
                        )));
                    }
                    Ok(src.to_vec())
                })
                .collect();
            let shards = shards?;
            // Release kernel page cache for the raw PLE safetensors files now that 1× RAM copy is resident.
            inspector.advise_dontneed_loaded_shards();
            drop(inspector);
            tracing::info!(
                ple_layer,
                mode = "resident_ram",
                shards = shard_names.len(),
                total_rows,
                total_mib = total_bytes / (1024 * 1024),
                avail_ram_mib = avail_ram.map(|b| b / (1024 * 1024)).unwrap_or(0),
                num_heads,
                head_dim,
                eos_token_id,
                elapsed_s = format_args!("{:.2}", t_open.elapsed().as_secs_f64()),
                global_scale = ?global_scale,
                "loaded single-copy resident-RAM RealPleDiskTable (zero page faults!)"
            );
            PleShardBacking::ResidentRam { shards, dtypes }
        } else {
            let unique_files: HashSet<usize> = shard_views.iter().map(|v| v.0).collect();
            for fidx in unique_files {
                inspector.advise_random_shard(fidx);
            }
            tracing::info!(
                ple_layer,
                mode = "mmap_fallback",
                shards = shard_names.len(),
                total_rows,
                total_mib = total_bytes / (1024 * 1024),
                avail_ram_mib = avail_ram.map(|b| b / (1024 * 1024)).unwrap_or(0),
                num_heads,
                head_dim,
                eos_token_id,
                global_scale = ?global_scale,
                "opened zero-alloc shared RealPleDiskTable via mmap (set SM75_PLE_RAM_MODE=ram to force RAM)"
            );
            PleShardBacking::MmapFallback {
                inspector,
                views: shard_views,
            }
        };

        Ok(Arc::new(Self {
            backing,
            shard_names,
            shard_row_starts,
            shard_luts,
            total_rows,
            total_bytes,
            head_dim,
            num_heads,
            layer_multipliers,
            ngram_heads_offsets,
            ngram_heads_vocab_sizes,
            eos_token_id,
        }))
    }

    pub fn eos_token_id(&self) -> i64 {
        self.eos_token_id
    }

    pub fn is_resident_ram(&self) -> bool {
        matches!(self.backing, PleShardBacking::ResidentRam { .. })
    }

    pub fn embed_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    pub fn shard_count(&self) -> usize {
        self.shard_names.len()
    }

    pub fn total_rows(&self) -> u64 {
        self.total_rows
    }

    #[inline]
    pub(super) fn gather_one_token_into_slice(&self, cands: &[i64; 3], dst_row: &mut [u16]) -> Result<()> {
        let hd = self.head_dim;
        for g in 0..self.num_heads {
            let order = (g / 8) + 2; // 2 for g=0..7, 3 for g=8..15
            let mut mixed = cands[0].wrapping_mul(self.layer_multipliers[0]);
            for shift in 1..order {
                mixed ^= cands[shift].wrapping_mul(self.layer_multipliers[shift]);
            }
            let vocab_sz = self.ngram_heads_vocab_sizes[g];
            let rem = if vocab_sz > 0 {
                mixed.rem_euclid(vocab_sz)
            } else {
                0
            };
            let row_id = (self.ngram_heads_offsets[g] + rem) as u64;
            if row_id >= self.total_rows {
                return Err(Sm75Error::Loader(format!(
                    "PLE row_id={row_id} out of bounds (total_rows={})",
                    self.total_rows
                )));
            }
            let shard_idx = self
                .shard_row_starts
                .partition_point(|&start| start <= row_id)
                .saturating_sub(1);
            let local_row = (row_id - self.shard_row_starts[shard_idx]) as usize;
            let (bytes, dtype): (&[u8], SafeDType) = match &self.backing {
                PleShardBacking::ResidentRam { shards, dtypes } => {
                    let dtype = dtypes[shard_idx];
                    let row_bytes = hd * dtype.element_bytes();
                    let off = local_row * row_bytes;
                    let end = off + row_bytes;
                    let buf = &shards[shard_idx];
                    if end > buf.len() {
                        return Err(Sm75Error::Loader(format!(
                            "PLE RAM shard '{}' slice [{off}..{end}] exceeds {} B",
                            self.shard_names[shard_idx],
                            buf.len()
                        )));
                    }
                    (&buf[off..end], dtype)
                }
                PleShardBacking::MmapFallback { inspector, views } => {
                    let (file_idx, base_off, byte_len, dtype) = views[shard_idx];
                    let row_bytes = hd * dtype.element_bytes();
                    let off = local_row * row_bytes;
                    let end = off + row_bytes;
                    if end > byte_len {
                        return Err(Sm75Error::Loader(format!(
                            "PLE shard '{}' slice [{off}..{end}] exceeds {byte_len} B",
                            self.shard_names[shard_idx],
                        )));
                    }
                    let slice = inspector.shard_bytes_at(file_idx, base_off + off, row_bytes);
                    if slice.len() < row_bytes {
                        return Err(Sm75Error::Loader(format!(
                            "PLE shard '{}' short mmap slice {} < {row_bytes} B",
                            self.shard_names[shard_idx],
                            slice.len()
                        )));
                    }
                    (slice, dtype)
                }
            };
            let dst_head = &mut dst_row[g * hd..(g + 1) * hd];
            match dtype {
                SafeDType::F8E4M3 | SafeDType::U8 => {
                    let lut = &self.shard_luts[shard_idx];
                    for (dst, &b) in dst_head.iter_mut().zip(bytes.iter()) {
                        *dst = lut[b as usize];
                    }
                }
                SafeDType::BF16 => {
                    for (dst, chunk) in dst_head.iter_mut().zip(bytes.chunks_exact(2)) {
                        let v = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                        *dst = f32_to_f16_bits_clamped(v);
                    }
                }
                SafeDType::F16 => {
                    for (dst, chunk) in dst_head.iter_mut().zip(bytes.chunks_exact(2)) {
                        *dst = u16::from_le_bytes([chunk[0], chunk[1]]);
                    }
                }
                other => {
                    return Err(Sm75Error::Loader(format!(
                        "unsupported PLE shard dtype {:?}",
                        other
                    )));
                }
            }
        }
        Ok(())
    }

    /// Compute exact Qwen4 N-gram hash indices and gather `[tokens.len(), num_heads * head_dim]`
    /// FP16 embeddings into `out_f16`, updating `history = [prev1, prev2]` in place.
    /// Zero HashMap lookups; uses `rayon` parallelism automatically for prefill (`>= 256` tokens).
    pub fn gather_tokens_into(
        &self,
        tokens: &[u32],
        history: &mut [i64; 2],
        out_f16: &mut Vec<u16>,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let eos = self.eos_token_id;
        let embed_dim = self.num_heads * self.head_dim;
        let base_len = out_f16.len();
        out_f16.resize(base_len + tokens.len() * embed_dim, 0u16);
        let dst_all = &mut out_f16[base_len..];

        if tokens.len() < 256 {
            for (t_idx, &tok) in tokens.iter().enumerate() {
                let c0 = tok as i64;
                let mut crossed_eos = false;
                let mut cands = [eos; 3];
                cands[0] = c0;
                for shift in 1..=2 {
                    if crossed_eos {
                        cands[shift] = eos;
                    } else {
                        let h = history[shift - 1];
                        if h == eos {
                            crossed_eos = true;
                            cands[shift] = eos;
                        } else {
                            cands[shift] = h;
                        }
                    }
                }
                self.gather_one_token_into_slice(
                    &cands,
                    &mut dst_all[t_idx * embed_dim..(t_idx + 1) * embed_dim],
                )?;
                history[1] = history[0];
                history[0] = c0;
            }
            return Ok(());
        }

        // Prefill fast path (>= 256 tokens): precompute shift triples in O(T) (~0.01ms),
        // then gather all rows in parallel across CPU cores via rayon!
        let mut all_cands: Vec<[i64; 3]> = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            let c0 = tok as i64;
            let mut crossed_eos = false;
            let mut cands = [eos; 3];
            cands[0] = c0;
            for shift in 1..=2 {
                if crossed_eos {
                    cands[shift] = eos;
                } else {
                    let h = history[shift - 1];
                    if h == eos {
                        crossed_eos = true;
                        cands[shift] = eos;
                    } else {
                        cands[shift] = h;
                    }
                }
            }
            all_cands.push(cands);
            history[1] = history[0];
            history[0] = c0;
        }
        dst_all
            .par_chunks_exact_mut(embed_dim)
            .zip(all_cands.par_iter())
            .try_for_each(|(row_out, cands)| self.gather_one_token_into_slice(cands, row_out))
    }

    /// Stateless rollback-safe PLE gather seeded directly from `SequenceStep::ple_prev2_tokens`
    /// (`[tok[pos-2], tok[pos-1]]` padded with `self.eos_token_id` when `pos < 2`).
    pub fn gather_tokens_from_prev2(
        &self,
        tokens: &[u32],
        start_pos: u32,
        prev2: [u32; 2],
        out_f16: &mut Vec<u16>,
    ) -> Result<()> {
        let eos = self.eos_token_id;
        let mut history = match start_pos {
            0 => [eos, eos],
            1 => [prev2[1] as i64, eos],
            _ => [prev2[1] as i64, prev2[0] as i64],
        };
        self.gather_tokens_into(tokens, &mut history, out_f16)
    }

    /// Zero-copy direct-into-slice PLE gather (P0-5 async Prefill overlap): writes
    /// `[tokens.len() * embed_dim]` FP16 values directly into caller's pinned staging buffer
    /// without intermediate `Vec<u16>` allocation or memcpy.
    pub fn gather_tokens_from_prev2_into_slice(
        &self,
        tokens: &[u32],
        start_pos: u32,
        prev2: [u32; 2],
        dst_all: &mut [u16],
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let embed_dim = self.num_heads * self.head_dim;
        let need = tokens.len() * embed_dim;
        if dst_all.len() < need {
            return Err(Sm75Error::InvalidConfig(format!(
                "PLE gather_tokens_from_prev2_into_slice dst len {} < needed {need}",
                dst_all.len()
            )));
        }
        let eos = self.eos_token_id;
        let mut history = match start_pos {
            0 => [eos, eos],
            1 => [prev2[1] as i64, eos],
            _ => [prev2[1] as i64, prev2[0] as i64],
        };
        let dst = &mut dst_all[..need];
        if tokens.len() < 256 {
            for (t_idx, &tok) in tokens.iter().enumerate() {
                let c0 = tok as i64;
                let mut crossed_eos = false;
                let mut cands = [eos; 3];
                cands[0] = c0;
                for shift in 1..=2 {
                    if crossed_eos {
                        cands[shift] = eos;
                    } else {
                        let h = history[shift - 1];
                        if h == eos {
                            crossed_eos = true;
                            cands[shift] = eos;
                        } else {
                            cands[shift] = h;
                        }
                    }
                }
                self.gather_one_token_into_slice(
                    &cands,
                    &mut dst[t_idx * embed_dim..(t_idx + 1) * embed_dim],
                )?;
                history[1] = history[0];
                history[0] = c0;
            }
            return Ok(());
        }
        let mut all_cands: Vec<[i64; 3]> = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            let c0 = tok as i64;
            let mut crossed_eos = false;
            let mut cands = [eos; 3];
            cands[0] = c0;
            for shift in 1..=2 {
                if crossed_eos {
                    cands[shift] = eos;
                } else {
                    let h = history[shift - 1];
                    if h == eos {
                        crossed_eos = true;
                        cands[shift] = eos;
                    } else {
                        cands[shift] = h;
                    }
                }
            }
            all_cands.push(cands);
            history[1] = history[0];
            history[0] = c0;
        }
        dst.par_chunks_exact_mut(embed_dim)
            .zip(all_cands.par_iter())
            .try_for_each(|(row_out, cands)| self.gather_one_token_into_slice(cands, row_out))
    }
}
