//! Unified `SM75PK02` `.sm75pack` v2 metadata & tensor serialization/hydration helpers
//! shared across Qwen4, Qwen3.8, Muse-Glimmer, and all speculative drafters (closing Drift D10).
//!
//! Wires directly against Wave 0's:
//! - `sm75_loader::cache::{PackLayoutFlags, fingerprint_binary_file, fingerprint_binary_file_fast}`
//! - `sm75_loader::pack::{finite_f32, serialize_json_finite, deserialize_json_with_null_f32_recovery}`
//!
//! Guarantees that non-finite floats (e.g. `Int8QuantSummary::min_sqnr_db == f32::INFINITY` when
//! `sqnr_count == 0`) NEVER serialize as JSON `null`, and any legacy packs with `null` float fields
//! recover transparently on warm hydration!

use crate::common::weights::{
    upload_f32, CublasLtInt8PerChannel, DenseLinearWeight, Int8FlatWeight, Int8QuantSummary,
    Nvfp4LinearWeight, CUBLASLT_INT8_PER_CH_SQNR_MIN_DB,
};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sm75_core::{Result, Sm75Error};
use sm75_cuda::{CudaRuntime, DeviceBuffer};
use sm75_loader::{
    AsyncPackWriter, LayerPrecision, LoadedGpuTensor, ModelPackHydrator, PackEntryMeta, SafeDType,
};
use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

pub use sm75_loader::cache::{
    fingerprint_binary_file, fingerprint_binary_file_fast, PackLayoutFlags,
};
pub use sm75_loader::pack::{
    deserialize_json_with_null_f32_recovery, finite_f32, finite_f64, serialize_json_finite,
};

/// Unified `.sm75pack` v2 layout discriminator for [`DenseLinearWeight`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DensePackKind {
    Fp16,
    W8A8 {
        n: usize,
        k: usize,
        bs_is_humming: bool,
        #[serde(default)]
        has_cublaslt_pc: bool,
    },
    W8A16 {
        n: usize,
        k: usize,
        bs_is_humming: bool,
    },
}

/// Finite-safe `.sm75pack` v2 quantization telemetry summary (uses `sm75_loader::pack::finite_f32`
/// so `min_sqnr_db == f32::INFINITY` NEVER writes JSON `null` and breaks warm pack hydration!).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PackQuantSummary {
    pub quantized_tensors: usize,
    pub w8a16_tensors: usize,
    pub fp16_fallback_tensors: usize,
    pub sqnr_count: usize,
    #[serde(with = "sm75_loader::pack::finite_f64")]
    pub sqnr_sum_db: f64,
    #[serde(with = "sm75_loader::pack::finite_f32")]
    pub min_sqnr_db: f32,
    pub saved_vram_bytes: u64,
}

impl From<&Int8QuantSummary> for PackQuantSummary {
    fn from(s: &Int8QuantSummary) -> Self {
        Self {
            quantized_tensors: s.quantized_tensors,
            w8a16_tensors: s.w8a16_tensors,
            fp16_fallback_tensors: s.fp16_fallback_tensors,
            sqnr_count: s.sqnr_count,
            sqnr_sum_db: if s.sqnr_sum_db.is_finite() {
                s.sqnr_sum_db
            } else {
                0.0
            },
            min_sqnr_db: s.min_sqnr_db_reported(),
            saved_vram_bytes: s.saved_vram_bytes,
        }
    }
}

impl PackQuantSummary {
    pub fn into_int8_quant_summary(self) -> Int8QuantSummary {
        Int8QuantSummary {
            quantized_tensors: self.quantized_tensors,
            w8a16_tensors: self.w8a16_tensors,
            fp16_fallback_tensors: self.fp16_fallback_tensors,
            sqnr_count: self.sqnr_count,
            sqnr_sum_db: self.sqnr_sum_db,
            min_sqnr_db: if self.sqnr_count > 0 && self.min_sqnr_db.is_finite() {
                self.min_sqnr_db
            } else {
                f32::INFINITY
            },
            saved_vram_bytes: self.saved_vram_bytes,
        }
    }
}

/// Construct unified cross-model [`PackLayoutFlags`] replacing ad-hoc bit-shift ABI words
/// (closes Drift D10 across Qwen4, Qwen3.8, and Muse).
#[inline]
#[allow(clippy::too_many_arguments)]
pub const fn build_unified_pack_layout_flags(
    base_abi_version: u32,
    skinny_vec4: bool,
    lm_head_qpn4: bool,
    int8_cublaslt_shadow: bool,
    dual_fp16_cache: bool,
    include_spec_drafter: bool,
    arch_extra_bits: u16,
) -> PackLayoutFlags {
    PackLayoutFlags::new(base_abi_version)
        .with_skinny_vec4(skinny_vec4)
        .with_lm_head_qpn4(lm_head_qpn4)
        .with_int8_cublaslt_shadow(int8_cublaslt_shadow)
        .with_dual_fp16_cache(dual_fp16_cache)
        .with_spec_drafter(include_spec_drafter)
        .with_arch_extra_bits(arch_extra_bits)
}

/// Convert [`PackLayoutFlags`] to its canonical `u32` ABI word (bit-identical to Qwen4's bit layout).
#[inline(always)]
pub const fn compute_model_pack_abi_u32(flags: PackLayoutFlags) -> u32 {
    flags.to_abi_u32()
}

/// Serialize model/drafter JSON metadata into `.sm75pack` v2 using [`serialize_json_finite`]
/// so non-finite floats NEVER corrupt `.sm75pack` warm-cache manifests.
pub fn pack_write_json_meta<T: Serialize + ?Sized>(
    writer: &mut AsyncPackWriter,
    entry_name: &str,
    meta: &T,
) -> Result<()> {
    let bytes = serialize_json_finite(meta)?;
    writer.write_owned_tensor(
        entry_name.to_string(),
        SafeDType::U8,
        vec![bytes.len()],
        LayerPrecision::Fp16,
        false,
        PackEntryMeta {
            bs_is_humming_layout: false,
            scale2: None,
            sqnr_fallback_flags: 0,
            failed_experts: Vec::new(),
            quant_kind: "json_meta".to_string(),
        },
        bytes,
    )
}

/// Read and deserialize JSON metadata from `.sm75pack` v2 with automatic recovery from legacy
/// non-finite `null` float fields via [`deserialize_json_with_null_f32_recovery`].
pub fn pack_read_json_meta<T: DeserializeOwned>(
    hydrator: &ModelPackHydrator,
    entry_name: &str,
) -> Result<Option<T>> {
    if !hydrator.has_tensor(entry_name) {
        return Ok(None);
    }
    let raw = hydrator.read_tensor_to_vec(entry_name)?;
    let parsed = deserialize_json_with_null_f32_recovery::<T>(&raw)?;
    Ok(Some(parsed))
}

/// Write an arbitrary GPU `DeviceBuffer` to `.sm75pack` v2 via `AsyncPackWriter`.
pub fn pack_write_dev_buf(
    writer: &mut AsyncPackWriter,
    name: &str,
    buf: &DeviceBuffer,
    dtype: SafeDType,
    precision: LayerPrecision,
    repacked_for_sm75: bool,
    quant_kind: &str,
) -> Result<()> {
    let nbytes = buf.len();
    let mut data = vec![0u8; nbytes];
    buf.copy_to_host(&mut data)?;
    let elem_b = dtype.element_bytes().max(1);
    writer.write_owned_tensor(
        name.to_string(),
        dtype,
        vec![nbytes / elem_b],
        precision,
        repacked_for_sm75,
        PackEntryMeta {
            bs_is_humming_layout: false,
            scale2: None,
            sqnr_fallback_flags: 0,
            failed_experts: Vec::new(),
            quant_kind: quant_kind.to_string(),
        },
        data,
    )
}

/// Convenience helper writing an FP16 GPU buffer into `.sm75pack` v2.
#[inline]
pub fn pack_write_buf_f16(
    writer: &mut AsyncPackWriter,
    name: &str,
    buf: &DeviceBuffer,
) -> Result<()> {
    pack_write_dev_buf(
        writer,
        name,
        buf,
        SafeDType::F16,
        LayerPrecision::Fp16,
        false,
        "fp16",
    )
}

/// Convenience helper writing an FP32 GPU buffer into `.sm75pack` v2.
#[inline]
pub fn pack_write_buf_f32(
    writer: &mut AsyncPackWriter,
    name: &str,
    buf: &DeviceBuffer,
) -> Result<()> {
    pack_write_dev_buf(
        writer,
        name,
        buf,
        SafeDType::F32,
        LayerPrecision::Fp16,
        false,
        "fp32",
    )
}

/// Write a [`DenseLinearWeight`] (`Fp16`, `Int8W8A8` + optional cuBLASLt shadow, or `Int8W8A16`)
/// into `.sm75pack` v2 and record its [`DensePackKind`] in `dense_kinds`.
pub fn pack_write_dense_weight(
    writer: &mut AsyncPackWriter,
    dense_kinds: &mut HashMap<String, DensePackKind>,
    key: &str,
    w: &DenseLinearWeight,
) -> Result<()> {
    match w {
        DenseLinearWeight::Fp16(buf) => {
            dense_kinds.insert(key.to_string(), DensePackKind::Fp16);
            pack_write_buf_f16(writer, key, buf)
        }
        DenseLinearWeight::Int8W8A8(flat) => {
            let has_pc = flat.cublaslt_per_ch.is_some();
            dense_kinds.insert(
                key.to_string(),
                DensePackKind::W8A8 {
                    n: flat.n,
                    k: flat.k,
                    bs_is_humming: flat.bs_is_humming_layout,
                    has_cublaslt_pc: has_pc,
                },
            );
            let mut qbuf = vec![0i8; flat.qweight_flat.len()];
            let mut sbuf = vec![0f32; flat.w_scale.len() / 4];
            flat.qweight_flat
                .copy_to_host(bytemuck::cast_slice_mut(&mut qbuf))?;
            flat.w_scale
                .copy_to_host(bytemuck::cast_slice_mut(&mut sbuf))?;
            writer.write_int8_raw(
                key,
                &qbuf,
                &sbuf,
                flat.n,
                flat.k,
                None,
                flat.bs_is_humming_layout,
                0,
                Vec::new(),
            )?;
            if let Some(ref pc) = flat.cublaslt_per_ch {
                pack_write_dev_buf(
                    writer,
                    &format!("{key}.cublaslt_q"),
                    &pc.qweight_rowmajor,
                    SafeDType::U8,
                    LayerPrecision::Fp16,
                    false,
                    "int8_pc_rm",
                )?;
                pack_write_dev_buf(
                    writer,
                    &format!("{key}.cublaslt_s"),
                    &pc.w_scale_ch,
                    SafeDType::F32,
                    LayerPrecision::Fp16,
                    false,
                    "int8_pc_s",
                )?;
            }
            Ok(())
        }
        DenseLinearWeight::Int8W8A16(flat) => {
            dense_kinds.insert(
                key.to_string(),
                DensePackKind::W8A16 {
                    n: flat.n,
                    k: flat.k,
                    bs_is_humming: flat.bs_is_humming_layout,
                },
            );
            let mut qbuf = vec![0i8; flat.qweight_flat.len()];
            let mut sbuf = vec![0f32; flat.w_scale.len() / 4];
            flat.qweight_flat
                .copy_to_host(bytemuck::cast_slice_mut(&mut qbuf))?;
            flat.w_scale
                .copy_to_host(bytemuck::cast_slice_mut(&mut sbuf))?;
            writer.write_int8_raw(
                key,
                &qbuf,
                &sbuf,
                flat.n,
                flat.k,
                None,
                flat.bs_is_humming_layout,
                0,
                Vec::new(),
            )
        }
    }
}

/// Write a Humming-repacked [`Nvfp4LinearWeight`] (`repacked` + `scale` + `scale2` metadata)
/// into `.sm75pack` v2.
pub fn pack_write_nvfp4_linear(
    writer: &mut AsyncPackWriter,
    key: &str,
    w: &Nvfp4LinearWeight,
) -> Result<()> {
    let mut rep = vec![0u8; w.repacked.len()];
    let mut sc = vec![0u8; w.scale.len()];
    w.repacked.copy_to_host(&mut rep)?;
    w.scale.copy_to_host(&mut sc)?;
    writer.write_owned_tensor(
        format!("{key}.nvfp4_repacked"),
        SafeDType::U8,
        vec![w.shape_n, w.shape_k / 2],
        LayerPrecision::Nvfp4,
        true,
        PackEntryMeta {
            bs_is_humming_layout: true,
            scale2: Some(if w.scale2_host.is_finite() {
                w.scale2_host
            } else {
                1.0
            }),
            sqnr_fallback_flags: 0,
            failed_experts: Vec::new(),
            quant_kind: "nvfp4_repacked".to_string(),
        },
        rep,
    )?;
    writer.write_owned_tensor(
        format!("{key}.nvfp4_scale"),
        SafeDType::U8,
        vec![sc.len()],
        LayerPrecision::Nvfp4,
        true,
        PackEntryMeta {
            bs_is_humming_layout: true,
            scale2: Some(if w.scale2_host.is_finite() {
                w.scale2_host
            } else {
                1.0
            }),
            sqnr_fallback_flags: 0,
            failed_experts: Vec::new(),
            quant_kind: "nvfp4_scale".to_string(),
        },
        sc,
    )
}

/// Remove a required GPU `DeviceBuffer` from a hydrated `.sm75pack` tensor map.
#[inline]
pub fn pack_take_buf(
    map: &mut HashMap<String, LoadedGpuTensor>,
    key: &str,
) -> Result<DeviceBuffer> {
    map.remove(key)
        .map(|t| t.buffer)
        .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing required GPU tensor '{key}'")))
}

/// Hydrate a [`DenseLinearWeight`] from a `.sm75pack` GPU tensor map + [`DensePackKind`] table.
pub fn pack_take_dense_weight(
    map: &mut HashMap<String, LoadedGpuTensor>,
    dense_kinds: &HashMap<String, DensePackKind>,
    key: &str,
    has_humming_int8: bool,
) -> Result<DenseLinearWeight> {
    let kind = dense_kinds
        .get(key)
        .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing dense_kind for '{key}'")))?;
    match kind {
        DensePackKind::Fp16 => Ok(DenseLinearWeight::Fp16(pack_take_buf(map, key)?)),
        DensePackKind::W8A8 {
            n,
            k,
            bs_is_humming,
            has_cublaslt_pc,
        } => {
            let qweight_flat = pack_take_buf(map, &format!("{key}.qweight_flat"))?;
            let w_scale = pack_take_buf(map, &format!("{key}.w_scale"))?;
            let cublaslt_per_ch = if *has_cublaslt_pc {
                let qweight_rowmajor = pack_take_buf(map, &format!("{key}.cublaslt_q"))?;
                let w_scale_ch = pack_take_buf(map, &format!("{key}.cublaslt_s"))?;
                Some(CublasLtInt8PerChannel {
                    qweight_rowmajor,
                    w_scale_ch,
                    sqnr_db: CUBLASLT_INT8_PER_CH_SQNR_MIN_DB,
                })
            } else {
                None
            };
            Ok(DenseLinearWeight::Int8W8A8(Arc::new(Int8FlatWeight {
                qweight_flat,
                w_scale,
                n: *n,
                k: *k,
                bs_is_humming_layout: *bs_is_humming,
                humming_supported: AtomicBool::new(has_humming_int8 && *bs_is_humming),
                humming_sk_supported: AtomicBool::new(
                    has_humming_int8 && *bs_is_humming && *n <= 512 && *k >= 2048,
                ),
                cublaslt_per_ch,
            })))
        }
        DensePackKind::W8A16 {
            n,
            k,
            bs_is_humming,
        } => {
            let qweight_flat = pack_take_buf(map, &format!("{key}.qweight_flat"))?;
            let w_scale = pack_take_buf(map, &format!("{key}.w_scale"))?;
            Ok(DenseLinearWeight::Int8W8A16(Arc::new(Int8FlatWeight {
                qweight_flat,
                w_scale,
                n: *n,
                k: *k,
                bs_is_humming_layout: *bs_is_humming,
                humming_supported: AtomicBool::new(has_humming_int8 && *bs_is_humming),
                humming_sk_supported: AtomicBool::new(
                    has_humming_int8 && *bs_is_humming && *n <= 512 && *k >= 2048,
                ),
                cublaslt_per_ch: None,
            })))
        }
    }
}

/// Hydrate a [`Nvfp4LinearWeight`] directly from a `.sm75pack` GPU tensor map.
pub fn pack_hydrate_nvfp4_linear(
    runtime: &Arc<CudaRuntime>,
    map: &mut HashMap<String, LoadedGpuTensor>,
    hydrator: &ModelPackHydrator,
    key: &str,
) -> Result<Nvfp4LinearWeight> {
    let rep_name = format!("{key}.nvfp4_repacked");
    let sc_name = format!("{key}.nvfp4_scale");
    let entry = hydrator
        .entries()
        .iter()
        .find(|e| e.name == rep_name)
        .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing manifest entry '{rep_name}'")))?;
    let shape_n = entry.shape.first().copied().unwrap_or(0);
    let shape_k = entry.shape.get(1).copied().unwrap_or(0).saturating_mul(2);
    let scale2_host = entry.scale2.filter(|v| v.is_finite()).unwrap_or(1.0);
    let repacked = pack_take_buf(map, &rep_name)?;
    let scale = pack_take_buf(map, &sc_name)?;
    let scale2 = upload_f32(runtime, &[scale2_host])?;
    Ok(Nvfp4LinearWeight {
        repacked,
        scale,
        scale2,
        scale2_host,
        shape_n,
        shape_k,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_quant_summary_survives_infinity_and_legacy_null_json() {
        let mut q = Int8QuantSummary::default();
        assert!(q.min_sqnr_db.is_infinite());
        let p = PackQuantSummary::from(&q);
        let bytes = serialize_json_finite(&p).unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        assert!(!text.contains("null"), "finite JSON must never contain null: {text}");

        // Legacy pack written before Wave 0 with `"min_sqnr_db": null` recovers cleanly!
        let legacy = br#"{"quantized_tensors":0,"w8a16_tensors":0,"fp16_fallback_tensors":0,"sqnr_count":0,"sqnr_sum_db":0.0,"min_sqnr_db":null,"saved_vram_bytes":0}"#;
        let recovered: PackQuantSummary =
            deserialize_json_with_null_f32_recovery(legacy).unwrap();
        assert_eq!(recovered.min_sqnr_db, 0.0);
        q.record_quantized(true, 42.5, 1024);
        assert_eq!(PackQuantSummary::from(&q).min_sqnr_db, 42.5);
    }

    #[test]
    fn unified_pack_layout_flags_preserve_qwen4_abi_bit_positions() {
        let flags = build_unified_pack_layout_flags(2, true, true, false, true, true, 0);
        let abi = compute_model_pack_abi_u32(flags);
        assert_eq!(
            abi,
            2 | PackLayoutFlags::BIT_SKINNY_VEC4
                | PackLayoutFlags::BIT_LM_HEAD_QPN4
                | PackLayoutFlags::BIT_DUAL_FP16_CACHE
                | PackLayoutFlags::BIT_INCLUDE_SPEC_DRAFTER
        );
        assert_eq!(PackLayoutFlags::from_abi_u32(abi), flags);
    }
}
