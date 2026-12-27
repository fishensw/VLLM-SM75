//! C-ABI v1 FFI bindings and dynamic loader for `libvllm_sm75_aot.so`.

pub mod loader;
pub mod types;

pub use loader::{Sm75AotLibrary, SM75_QSA_TOPK_FAST_WS_PER_TOKEN};
pub use types::{
    sm75_fa2_d128_decode_scratch_bytes, sm75_fa2_d128_decode_scratch_bytes_56sm,
    sm75_moe_nvfp4_prefill_2cta_workspace_bytes,
    sm75_moe_prefill_fused_int8_g128_workspace_bytes, sm75_moe_prefill_fused_workspace_bytes,
    Sm75DType, Sm75DirectDcpArgs, Sm75FlashAttnArgs, Sm75FlashAttnMode, Sm75GdnForwardArgs,
    Sm75GdnPackQkArgs, Sm75HummingGemmArgs, Sm75HummingGemmKind, Sm75HummingInt8GemmArgs,
    Sm75HummingRepackArgs, Sm75HummingWeightDType, Sm75P2pAllReduceArgs, Sm75QsaKvFormat,
    Sm75QsaMergeSplitkArgs, Sm75QsaPagedArgs, Sm75Status, Sm75StatusCode, Sm75Stream,
    Sm75TopkSoftmaxArgs, SM75_AOT_ABI_VERSION, SM75_ERR_CUDA, SM75_ERR_DEVICE_ARCH,
    SM75_ERR_INVALID_ARG, SM75_ERR_UNSUPPORTED, SM75_FA2_D128_BM, SM75_FA2_D128_BN,
    SM75_FA2_D128_MAX_SPLITS, SM75_FA2_D128_MAX_SPLITS_56SM, SM75_FA2_D128_NVFP4_ROW_BYTES,
    SM75_INT8_SCALE_RAW_LAYOUT_BIT, SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED,
    SM75_MOE_PREFILL_ACCUM_FP32_EXACT, SM75_MOE_PREFILL_DEFAULT_DOWN_BAND_NTILES,
    SM75_MOE_PREFILL_QUANT_FP8_BLK128, SM75_MOE_PREFILL_QUANT_NVFP4, SM75_OK,
    SM75_P2P_UVA_CANARY_DEFAULT_PATTERN, SM75_QSA_BQ2_GROUP_SIZE,
    SM75_QSA_BQ2_MAX_UNION_BLOCKS, SM75_SKINNY_MOE_MAX_M_V0220,
};

pub fn abi_expected_version() -> i32 {
    SM75_AOT_ABI_VERSION
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn abi_version_constant_matches() {
        assert_eq!(abi_expected_version(), 1);
        assert_eq!(SM75_AOT_ABI_VERSION, 1);
        assert_eq!(Sm75StatusCode::from_raw(SM75_OK), Some(Sm75StatusCode::Ok));
        assert_eq!(
            Sm75StatusCode::from_raw(SM75_ERR_DEVICE_ARCH),
            Some(Sm75StatusCode::ErrDeviceArch)
        );
    }

    #[test]
    fn c_abi_struct_sizes_and_alignments_64bit() {
        if size_of::<usize>() != 8 {
            return;
        }

        // 1. Sm75TopkSoftmaxArgs: 3 ptrs (24) + i64 (8) + 5*i32 (20) + f32 (4) = 56
        assert_eq!(size_of::<Sm75TopkSoftmaxArgs>(), 56);
        assert_eq!(align_of::<Sm75TopkSoftmaxArgs>(), 8);
        assert_eq!(offset_of!(Sm75TopkSoftmaxArgs, num_tokens), 24);
        assert_eq!(offset_of!(Sm75TopkSoftmaxArgs, alpha_max), 52);

        // 2. Sm75DirectDcpArgs: 12 ptrs (96) + 7*i64 (56) + 4*i32 (16) = 168
        assert_eq!(size_of::<Sm75DirectDcpArgs>(), 168);
        assert_eq!(align_of::<Sm75DirectDcpArgs>(), 8);
        assert_eq!(offset_of!(Sm75DirectDcpArgs, num_tokens), 96);
        assert_eq!(offset_of!(Sm75DirectDcpArgs, world_size), 152);
        assert_eq!(offset_of!(Sm75DirectDcpArgs, is_lse_base_on_e), 164);

        // 3. Sm75QsaPagedArgs: 11 ptrs (88) + 2*f32 (8) + 14*i64 (112) + 11*i32 (44) + 4 pad = 256
        assert_eq!(size_of::<Sm75QsaPagedArgs>(), 256);
        assert_eq!(align_of::<Sm75QsaPagedArgs>(), 8);
        assert_eq!(offset_of!(Sm75QsaPagedArgs, softmax_scale), 88);
        assert_eq!(offset_of!(Sm75QsaPagedArgs, stride_q_row), 96);
        assert_eq!(offset_of!(Sm75QsaPagedArgs, rows), 208);
        assert_eq!(offset_of!(Sm75QsaPagedArgs, return_lse), 248);

        // 4. Sm75QsaMergeSplitkArgs: 5 ptrs (40) + 4*i64 (32) + 4*i32 (16) = 88
        assert_eq!(size_of::<Sm75QsaMergeSplitkArgs>(), 88);
        assert_eq!(align_of::<Sm75QsaMergeSplitkArgs>(), 8);
        assert_eq!(offset_of!(Sm75QsaMergeSplitkArgs, stride_out_row), 40);
        assert_eq!(offset_of!(Sm75QsaMergeSplitkArgs, return_lse), 84);

        // 5. Sm75GdnPackQkArgs: 4 ptrs (32) + i64 (8) + i32 (4) + 4 pad = 48
        assert_eq!(size_of::<Sm75GdnPackQkArgs>(), 48);
        assert_eq!(align_of::<Sm75GdnPackQkArgs>(), 8);
        assert_eq!(offset_of!(Sm75GdnPackQkArgs, total_rows), 32);
        assert_eq!(offset_of!(Sm75GdnPackQkArgs, q_heads), 40);

        // 6. Sm75GdnForwardArgs: 12 ptrs (96) + 8*i32 (32) + f32 (4) + 4 pad + 26*i64 (208) = 344
        assert_eq!(size_of::<Sm75GdnForwardArgs>(), 344);
        assert_eq!(align_of::<Sm75GdnForwardArgs>(), 8);
        assert_eq!(offset_of!(Sm75GdnForwardArgs, ckpt_capacity), 96);
        assert_eq!(offset_of!(Sm75GdnForwardArgs, scale), 128);
        assert_eq!(offset_of!(Sm75GdnForwardArgs, q_stride_b), 136);
        assert_eq!(offset_of!(Sm75GdnForwardArgs, ckpt_stride_col), 336);

        // 7. Sm75HummingGemmArgs: 11 ptrs (88) + 6*u32 (24) + 4*i32 (16) = 128
        assert_eq!(size_of::<Sm75HummingGemmArgs>(), 128);
        assert_eq!(align_of::<Sm75HummingGemmArgs>(), 8);
        assert_eq!(offset_of!(Sm75HummingGemmArgs, shape_m), 88);
        assert_eq!(offset_of!(Sm75HummingGemmArgs, use_stream_k), 124);

        // 8. Sm75HummingRepackArgs: 2 ptrs (16) + 4*i32 (16) = 32
        assert_eq!(size_of::<Sm75HummingRepackArgs>(), 32);
        assert_eq!(align_of::<Sm75HummingRepackArgs>(), 8);
        assert_eq!(offset_of!(Sm75HummingRepackArgs, weight_bits), 28);

        // 9. Sm75FlashAttnArgs: 11 ptrs (88) + usize (8) + 11*i32 (44) + f32 (4) = 144
        assert_eq!(size_of::<Sm75FlashAttnArgs>(), 144);
        assert_eq!(align_of::<Sm75FlashAttnArgs>(), 8);
        assert_eq!(offset_of!(Sm75FlashAttnArgs, workspace_bytes), 88);
        assert_eq!(offset_of!(Sm75FlashAttnArgs, batch_size), 96);
        assert_eq!(offset_of!(Sm75FlashAttnArgs, softmax_scale), 140);

        // 10. Sm75P2pAllReduceArgs: 9 ptrs (72) + i64 (8) + 4*i32 (16) + f32 (4) + 4 pad = 104
        assert_eq!(size_of::<Sm75P2pAllReduceArgs>(), 104);
        assert_eq!(align_of::<Sm75P2pAllReduceArgs>(), 8);
        assert_eq!(offset_of!(Sm75P2pAllReduceArgs, num_tokens), 72);
        assert_eq!(offset_of!(Sm75P2pAllReduceArgs, eps), 96);
    }

    #[test]
    fn search_candidates_include_standard_locations() {
        let paths = Sm75AotLibrary::search_candidates();
        assert!(paths
            .iter()
            .any(|p| p == std::path::Path::new("/usr/local/lib/libvllm_sm75_aot.so")));
        assert!(paths
            .iter()
            .any(|p| p == std::path::Path::new("./libvllm_sm75_aot.so")));
    }

    #[test]
    fn humming_companion_candidates_include_sibling_and_standard_locations() {
        let aot_path = std::path::Path::new("/opt/sm75/libvllm_sm75_aot.so");
        let paths = Sm75AotLibrary::humming_search_candidates(aot_path);
        assert!(paths
            .iter()
            .any(|p| p == std::path::Path::new("/opt/sm75/libhumming_sm75_aot.so")));
        assert!(paths
            .iter()
            .any(|p| p == std::path::Path::new("/usr/local/lib/libhumming_sm75_aot.so")));
        assert!(paths
            .iter()
            .any(|p| p == std::path::Path::new("./libhumming_sm75_aot.so")));
    }
}
