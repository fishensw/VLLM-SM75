//! Dynamic loader (`libloading`) and typed wrappers for `libvllm_sm75_aot.so`.

use crate::types::{
    Sm75DirectDcpArgs, Sm75FlashAttnArgs, Sm75GdnForwardArgs, Sm75GdnPackQkArgs,
    Sm75HummingGemmArgs, Sm75HummingInt8GemmArgs, Sm75HummingRepackArgs, Sm75P2pAllReduceArgs,
    Sm75QsaMergeSplitkArgs, Sm75QsaPagedArgs, Sm75Status, Sm75Stream, Sm75TopkSoftmaxArgs,
    SM75_AOT_ABI_VERSION, SM75_ERR_UNSUPPORTED, SM75_OK,
};
use libc::{c_char, c_int, c_void};
use libloading::Library;
use sm75_core::{Result, Sm75Error};
use std::path::{Path, PathBuf};

/// Per-token workspace size in bytes required by `sm75_qsa_topk_fast` (128B aligned).
pub const SM75_QSA_TOPK_FAST_WS_PER_TOKEN: usize = 73_856;

type FnAbiVersion = unsafe extern "C" fn() -> i32;
type FnVerifyDevice = unsafe extern "C" fn(i32) -> Sm75Status;
type FnTopkSoftmax = unsafe extern "C" fn(*const Sm75TopkSoftmaxArgs, Sm75Stream) -> Sm75Status;
type FnDirectDcp = unsafe extern "C" fn(*const Sm75DirectDcpArgs, Sm75Stream) -> Sm75Status;
type FnQsaPaged = unsafe extern "C" fn(*const Sm75QsaPagedArgs, Sm75Stream) -> Sm75Status;
type FnQsaMergeSplitk =
    unsafe extern "C" fn(*const Sm75QsaMergeSplitkArgs, Sm75Stream) -> Sm75Status;
type FnGdnPackQk = unsafe extern "C" fn(*const Sm75GdnPackQkArgs, Sm75Stream) -> Sm75Status;
type FnGdnForward = unsafe extern "C" fn(*const Sm75GdnForwardArgs, Sm75Stream) -> Sm75Status;
type FnGdnWu = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    *const c_void,
    *const c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    *mut c_void,
) -> c_int;
type FnGdnH = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *const c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *mut c_void,
) -> c_int;
type FnGdnO = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *const c_void,
    *const c_void,
    f32,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *mut c_void,
) -> c_int;
type FnHummingGemm = unsafe extern "C" fn(*const Sm75HummingGemmArgs, Sm75Stream) -> Sm75Status;
type FnHummingRepack = unsafe extern "C" fn(*const Sm75HummingRepackArgs, Sm75Stream) -> Sm75Status;
type FnHummingKernelCount = unsafe extern "C" fn() -> i32;
type FnFlashAttn = unsafe extern "C" fn(*const Sm75FlashAttnArgs, Sm75Stream) -> Sm75Status;
type FnHcExpand =
    unsafe extern "C" fn(*const c_void, *mut c_void, i64, i32, i32, Sm75Stream) -> Sm75Status;
type FnHcPreMix = unsafe extern "C" fn(
    *const c_void,
    *const f32,
    *const f32,
    *mut c_void,
    i64,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnHcPostMix = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const f32,
    *const f32,
    *mut c_void,
    i64,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnHcCollapse = unsafe extern "C" fn(
    *const c_void,
    *const f32,
    *mut c_void,
    i64,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnHcDynamicGates = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const f32,
    *const f32,
    *const f32,
    f32,
    *mut f32,
    *mut f32,
    *mut f32,
    i64,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnPleEngramGateFuse = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    i64,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnPleDilatedConv1d = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut c_void,
    *const i32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const i32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaKvQuantStore = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const i64,
    *mut c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaMqaIndexer = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const i32,
    *const i32,
    *const i32,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaPersistentTopk = unsafe extern "C" fn(
    *const f32,
    *const i32,
    *mut i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnGdnCausalConv1d = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *const i32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const i32,
    Sm75Stream,
) -> Sm75Status;
type FnGdnFusedSigmoidGating = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const f32,
    *const f32,
    *mut f32,
    *mut f32,
    i64,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnGdnStateRollback = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    *const f32,
    *mut f32,
    *const i32,
    *const i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnDflash2GroupedConv = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnP2pAllReduce = unsafe extern "C" fn(*const Sm75P2pAllReduceArgs, Sm75Stream) -> Sm75Status;
type FnRmsNorm = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut c_void,
    i64,
    i32,
    f32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnFusedAddRmsNorm = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *const c_void,
    i64,
    i32,
    f32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnQkRmsNorm = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    i64,
    i32,
    i32,
    f32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnSiluAndMul =
    unsafe extern "C" fn(*const c_void, *mut c_void, i64, i32, Sm75Stream) -> Sm75Status;
type FnInterleavedMrope3d = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *const i32,
    *const f32,
    i64,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnArgmax =
    unsafe extern "C" fn(*const c_void, *mut i32, i32, i32, Sm75Stream) -> Sm75Status;
type FnVitPosEmbedBilinear = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const i32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnVitRope2d = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *const f32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnVitDeepstackInject = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnVitLayerNorm = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    i64,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnVitBiasAct = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    i64,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnEmbeddingLookupHc = unsafe extern "C" fn(
    *const c_void,
    *const i32,
    *mut c_void,
    i64,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnHcCombineNorm = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    i64,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnHcSiluDiv = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    i64,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnHcGateMix = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut c_void,
    i64,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnPleGate = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    i64,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnPleDilatedConvAdd = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut c_void,
    *const c_void,
    *mut c_void,
    *const i32,
    *const i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnGdnSplitL2norm = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    i64,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnGdnRmsnormSiluGate = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    i64,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaSplitQgate = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    *mut c_void,
    i64,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaNeoxPartialRope = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *const i32,
    i64,
    i32,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnMoeAlignEpTokens = unsafe extern "C" fn(
    *const i32,
    *mut u32,
    *mut u32,
    *mut u32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnMoeScatterAddShared = unsafe extern "C" fn(
    *const c_void,
    *const i32,
    *const c_void,
    *const c_void,
    *mut c_void,
    i64,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnArgmaxWithVal = unsafe extern "C" fn(
    *const c_void,
    *mut i32,
    *mut f32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnFp8DequantF16 = unsafe extern "C" fn(
    *const u8,
    *const c_void,
    i32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;

// Section 11: Waves 1-3 C-ABI function pointer types
type FnGdnChunkLocalCumsum = unsafe extern "C" fn(
    *const f32,
    *mut f32,
    *const i32,
    *mut i32,
    *mut i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaReluSum4Heads = unsafe extern "C" fn(
    *const c_void,
    *const i32,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaDequantKvRange = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const i32,
    *const i32,
    *const c_void,
    *mut c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaPrefillSoftmaxMask = unsafe extern "C" fn(
    *const c_void,
    *const i32,
    *const i32,
    *mut f32,
    *mut f32,
    *mut c_void,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaOnlineSoftmaxUpdate = unsafe extern "C" fn(
    *const f32,
    *const i32,
    *const i32,
    *mut f32,
    *mut f32,
    *mut c_void,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaPrefillFinalizeGate = unsafe extern "C" fn(
    *const f32,
    *const f32,
    *const f32,
    *const c_void,
    *mut c_void,
    *mut f32,
    i32,
    i32,
    f32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnMoeAlignEpCompact = unsafe extern "C" fn(
    *const i32,
    *const f32,
    *mut u32,
    *mut u32,
    *mut u32,
    *mut u32,
    *mut i32,
    *mut i32,
    *mut f32,
    *mut u32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnMoeGatherCompact = unsafe extern "C" fn(
    *const c_void,
    *const i32,
    *const u32,
    *mut c_void,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnSiluAndMulCompact = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    *const u32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnMoeScatterAddCompact = unsafe extern "C" fn(
    *const c_void,
    *const i32,
    *const c_void,
    *const c_void,
    *mut c_void,
    i64,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnHummingSelectBlockM =
    unsafe extern "C" fn(i32, i32, u32, u32, u32, u32, i32, i32) -> u32;
type FnHummingGemmBm =
    unsafe extern "C" fn(*const Sm75HummingGemmArgs, u32, Sm75Stream) -> Sm75Status;
type FnGdnForwardIndexed =
    unsafe extern "C" fn(*const Sm75GdnForwardArgs, *const i32, i32, Sm75Stream) -> Sm75Status;
type FnP2pAllReduceHcCombineNorm = unsafe extern "C" fn(
    *const Sm75P2pAllReduceArgs,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnP2pAllReduceFp32 = unsafe extern "C" fn(
    *const f32,
    *mut f32,
    *const u64,
    *const u64,
    *mut f32,
    *mut u32,
    *mut u64,
    i64,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnP2pAllGatherFp16 = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    *const u64,
    *const u64,
    *mut c_void,
    *mut u32,
    *mut u64,
    i64,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnFp16GemvNt = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnVocabParallelEmbedHc = unsafe extern "C" fn(
    *const c_void,
    *const i32,
    *mut c_void,
    i64,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnTopkVocabFp16 = unsafe extern "C" fn(
    *const c_void,
    *mut i32,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnApplyRepPenaltyAndSample = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    *const i32,
    *const f32,
    *const f32,
    *const i32,
    *const f32,
    *const f32,
    *const u64,
    *mut i32,
    *mut f32,
    *mut i32,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaDcpLocalizePacked = unsafe extern "C" fn(
    *const i32,
    *mut i32,
    *mut i32,
    i64,
    i64,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaDcpGateF32ToF16 = unsafe extern "C" fn(
    *const f32,
    *const c_void,
    *mut c_void,
    i64,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnGdnSpecVerify = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const f32,
    *const f32,
    *mut f32,
    *mut c_void,
    *const i32,
    *const i32,
    *const i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnGdnCausalConv1dSpec = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *const i32,
    *const i32,
    *const i32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnPleDilatedConvSpec = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut c_void,
    *const c_void,
    *mut c_void,
    *const i32,
    *const i32,
    *const i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnDflash2DynamicGroupedConv = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnDflash2ResidualRmsNormF32 = unsafe extern "C" fn(
    *const c_void,
    *const f32,
    *const c_void,
    *mut c_void,
    *mut f32,
    i64,
    i32,
    f32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnDflash2KvRingStore = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const i32,
    *mut c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnDflash2SwaAttn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const i32,
    *const i32,
    *const f32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnDflash2CandidateEdgePartial = unsafe extern "C" fn(
    *const i32,
    *const i32,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaCompressStore = unsafe extern "C" fn(
    *const c_void,
    *const i64,
    *const i64,
    *const i32,
    *mut c_void,
    *const c_void,
    *const i32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    f32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaMqaPagedDecode = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const i32,
    *const i32,
    *const i32,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaExpandBlockIndices = unsafe extern "C" fn(
    *const i32,
    *const i64,
    *const i32,
    *mut i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnHcDownInjSiluGemv = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnHcUpGateMixGemv = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnDirectDcpGatedFp16 = unsafe extern "C" fn(
    *const Sm75DirectDcpArgs,
    *const c_void,
    *mut c_void,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaTopkFast = unsafe extern "C" fn(
    *const f32,
    *const i32,
    *mut i32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnCopyStridedRowsFp16 = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    i64,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnVocabRowLseFp16 = unsafe extern "C" fn(
    *const c_void,
    *mut f32,
    *mut f32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnDflash2DynamicGroupedConvScaled = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const f32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnDflash2ResidualRmsNormBf16F32 = unsafe extern "C" fn(
    *const c_void,
    *const f32,
    *const c_void,
    *mut c_void,
    *mut f32,
    i64,
    i32,
    f32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnDflash2SwaAttnScaled = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const i32,
    *const i32,
    *const f32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnDflash2MlpEncodeBf16 = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    *mut f32,
    i64,
    i32,
    f32,
    f32,
    f32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnDflash2MlpSyncScales = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *mut f32,
    i64,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnDflash2AllEdgesPartial = unsafe extern "C" fn(
    *const i32,
    *const i32,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnP2pDmaAllGatherFp16 = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    *const u64,
    *const u64,
    *mut c_void,
    *mut u32,
    u64,
    i64,
    i64,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnP2pDmaReduceScatterFp16 = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    *const u64,
    *const u64,
    *mut c_void,
    *mut u32,
    u64,
    i64,
    i64,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
// Section 11p: R1-B (Contract C-R1B) SM75 native INT8 Group128 function pointer types
type FnHummingGemmInt8Group128 =
    unsafe extern "C" fn(*const Sm75HummingInt8GemmArgs, Sm75Stream) -> Sm75Status;
type FnHummingInt8KernelCount = unsafe extern "C" fn() -> i32;
type FnHummingRegisterInt8Fallback = unsafe extern "C" fn(
    i32,
    u32,
    u32,
    u32,
    i32,
    i32,
    u32,
    u32,
    u32,
    *mut c_void,
    *const c_char,
) -> Sm75Status;
type FnInt8GemvW8a8Group128 = unsafe extern "C" fn(
    *const i8,
    *const f32,
    *const i8,
    *const f32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnInt8GemvW8a16Group128 = unsafe extern "C" fn(
    *const c_void,
    *const i8,
    *const f32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnQuantizeDynamicGroup128Fp16ToInt8 =
    unsafe extern "C" fn(*const c_void, *mut i8, *mut f32, i32, i32, Sm75Stream) -> Sm75Status;
type FnRmsnormToInt8G128 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut i8,
    *mut f32,
    i32,
    i32,
    f32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnHcMixToInt8G128 = unsafe extern "C" fn(
    *const c_void,
    *const f32,
    *const f32,
    *const c_void,
    *mut i8,
    *mut f32,
    i32,
    i32,
    i32,
    f32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnSiluMulToInt8G128 =
    unsafe extern "C" fn(*const c_void, *mut i8, *mut f32, i32, i32, Sm75Stream) -> Sm75Status;
type FnInt8RepackFlatWeight =
    unsafe extern "C" fn(*const i8, *mut i8, i32, i32, i32, Sm75Stream) -> Sm75Status;
// Section 11q: R1-B.2 (Contract C-R1B.2) fused HyperConnection W8A16 GEMV & INT8 quant types
type FnHcDownInjGemvW8a16 = unsafe extern "C" fn(
    *const c_void,
    *const i8,
    *const f32,
    *const c_void,
    *mut f32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnHcUpGateMixGemvW8a16 = unsafe extern "C" fn(
    *const f32,
    *const i8,
    *const f32,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnHcCombineNormToInt8G128 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    *mut i8,
    *mut f32,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnHcSiluDivToInt8G128 =
    unsafe extern "C" fn(*const c_void, *mut i8, *mut f32, i32, i32, i32, Sm75Stream) -> Sm75Status;
// Section 11r: v0.3.0 Wave W2 (Contract C-V030-W2) SM75 native Tensor-Core & fused kernel types
type FnFusedQkNormRopeKvStore = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const i32,
    *const i64,
    *mut c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    f32,
    f32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnGdnWyPrepApFp16 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const f32,
    *const f32,
    *mut f32,
    *mut c_void,
    *mut c_void,
    *const i32,
    *const i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnGdnWyRecurrentOFp16 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const f32,
    *const f32,
    *mut c_void,
    *mut f32,
    *const i32,
    *const i32,
    *mut f32,
    *const i32,
    i64,
    f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnFa2D256PagedPrefillFp16 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const i32,
    *const i32,
    *const i32,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut f32,
    *mut c_void,
    usize,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnNvfp4RepackVec4 = unsafe extern "C" fn(
    *const u8,
    *const u8,
    *mut c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnSkinnyMoeNvfp4W13Swiglu = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const f32,
    *const u32,
    *const u32,
    *const u32,
    *const i32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnSkinnyMoeNvfp4W2SharedReduce = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const f32,
    *const u32,
    *const u32,
    *const u32,
    *const i32,
    *const f32,
    *const c_void,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnTransposedTcGemmFp16M28 =
    unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, i32, i32, i32, Sm75Stream) -> Sm75Status;
type FnTransposedTcGemmInt8G128M28 = unsafe extern "C" fn(
    *const i8,
    *const f32,
    *const i8,
    *const f32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaUnionPageVerifyM28 =
    unsafe extern "C" fn(*const Sm75QsaPagedArgs, i32, Sm75Stream) -> Sm75Status;
type FnQsaScorerHmmaM16n8k8 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const i32,
    *const i32,
    *const i32,
    *const f32,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnP2pTop1ReduceFp16 = unsafe extern "C" fn(
    *const i32,
    *const f32,
    *mut i32,
    *mut f32,
    *const u64,
    *const u64,
    *mut c_void,
    *mut u32,
    *mut u64,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnP2pSpecSelectorGraph = unsafe extern "C" fn(
    *const i32,
    *const i32,
    *const f32,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut i32,
    *mut i32,
    *mut f32,
    *const u64,
    *const u64,
    *mut c_void,
    *mut u32,
    *mut u64,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    f32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnLmHeadInt4Qpn4CertifyFp16 = unsafe extern "C" fn(
    *const c_void,
    *const u8,
    *const c_void,
    *const c_void,
    *const f32,
    *mut i32,
    *mut f32,
    *mut i32,
    *mut f32,
    *mut c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnMtpAdvanceDraftStep = unsafe extern "C" fn(
    *const i32,
    *mut i32,
    *mut i32,
    *mut i32,
    *mut i32,
    *mut i32,
    *mut i64,
    *const i32,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnMtpSyncCompact = unsafe extern "C" fn(
    *const c_void,
    *const i32,
    *const i32,
    *const i32,
    *const i32,
    *const i32,
    *mut i32,
    *mut i32,
    *mut c_void,
    *mut i32,
    *mut i32,
    *mut i32,
    *mut i32,
    *mut i64,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnLmHeadHotVocabNvfp4 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const f32,
    *const i32,
    *mut c_void,
    *mut i32,
    *mut f32,
    *mut c_void,
    usize,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
// Section 11t: v0.2.2 Wave M1-N1 (Contract C-V022-MT1) Skinny INT8 MoE, FA2 LSE, P2P Hier & Canary
type FnSkinnyMoeInt8G128W8a16 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const i32,
    *const f32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnMoeScatterAddWeightedCompactFp16 = unsafe extern "C" fn(
    *const c_void,
    *const f32,
    *const i32,
    *mut c_void,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnFa2D256PagedPrefillLseFp16 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const i32,
    *const i32,
    *const i32,
    *const i32,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut f32,
    *mut c_void,
    usize,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnP2pAllReduceFp32Hier = unsafe extern "C" fn(
    *const f32,
    *mut f32,
    *const u64,
    *const u64,
    *mut f32,
    *mut u32,
    *mut u64,
    i64,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnP2pAllGatherFp16Hier = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    *const u64,
    *const u64,
    *mut c_void,
    *mut u32,
    *mut u64,
    i64,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnP2pSmUvaCanary = unsafe extern "C" fn(*mut u64, u64, Sm75Stream) -> Sm75Status;
type FnQuantizePerRowI8Fp16 = unsafe extern "C" fn(
    *const c_void,
    *mut i8,
    *mut f32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnDequantI32PerRowColToFp16 = unsafe extern "C" fn(
    *const i32,
    *const f32,
    *const f32,
    *mut c_void,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
// Section 12: v0.2.1.0 (Contracts C-001 / C-002 / C-003)
// 100% Lossless FP16 P2P, QSA Causal Indexer, Muse-Glimmer FA2 D=128 & Ops
type FnP2pTp4DirectRsPush4Fp16 = unsafe extern "C" fn(
    *const *mut c_void,
    *mut c_void,
    *mut c_void,
    i32,
    i32,
    i64,
    Sm75Stream,
) -> Sm75Status;
type FnP2pHierPixNodeArFp16 = unsafe extern "C" fn(
    *const *mut c_void,
    *mut c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i64,
    Sm75Stream,
) -> Sm75Status;
type FnP2pArPostnormResPrenormFp16 = unsafe extern "C" fn(
    *const *mut c_void,
    *const c_void,
    *mut c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    f32,
    f32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaIndexerCausalScoresFp16 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const f32,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnFa2D128PagedPrefillFp16 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const i32,
    *const i32,
    *const i32,
    *mut c_void,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnFa2D128DecodeFp16 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const i32,
    *const i32,
    *mut c_void,
    *mut f32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnNvfp4EmbeddingLookupFp16 = unsafe extern "C" fn(
    *const i32,
    *const c_void,
    *const c_void,
    f32,
    *mut c_void,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnMuseQknormRopeKvStoreFp16 = unsafe extern "C" fn(
    *mut c_void,
    i32,
    *const i32,
    *const i32,
    *mut c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    f32,
    f32,
    i32,
    f32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnMuseSigmoidGateMulStridedFp16 = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnMusePostnormResPrenormFp16 = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    f32,
    f32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnSoftcapLogitsFp32 =
    unsafe extern "C" fn(*mut f32, i64, f32, f32, Sm75Stream) -> Sm75Status;
// Section 13: v0.2.2.0 (Contracts C-101 & C-102)
// Native SM75 Prefill QSA/GDN/HC-IMMA/Fused-MoE, Lossless PIX P2P Push4 & DFlash Peer Sum
type FnQsaPlanDirectBq4Dcp2 = unsafe extern "C" fn(
    *const i32,
    *const i32,
    i32,
    i32,
    i32,
    *mut i32,
    *mut u8,
    *mut i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaFlashBq4G8Bn32Ptx = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const f32,
    *const f32,
    *const i32,
    *const i32,
    *const u8,
    *const i32,
    *mut c_void,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaIndexerCausalSmemFp16Out = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const i32,
    *const f32,
    *mut u16,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaTopk5122PassSorted = unsafe extern "C" fn(
    *const u16,
    *const i32,
    *mut i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnDcp2A2aLseReduceFp16Gated = unsafe extern "C" fn(
    *const *mut c_void,
    *const *mut f32,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnGdnConv1dSplitL2normFp16 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *const i32,
    *const i32,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnHcStage1NormInt8InjSm75 = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut i8,
    *mut f32,
    *mut f32,
    *mut c_void,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnHcStage2UpImmaGateMixSm75 = unsafe extern "C" fn(
    *const i8,
    *const f32,
    *const i8,
    *const f32,
    *const c_void,
    *const f32,
    *const c_void,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnMoePrefillFusedSm75 = unsafe extern "C" fn(
    *const c_void,
    *const i32,
    *const f32,
    *const c_void,
    *const c_void,
    *const f32,
    *const c_void,
    *const c_void,
    *const f32,
    *mut c_void,
    *mut c_void,
    usize,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnP2pPushReducescatter4Fp16 = unsafe extern "C" fn(
    *const *mut c_void,
    *const c_void,
    *mut c_void,
    *const *mut u32,
    *mut u32,
    u32,
    i32,
    i32,
    i64,
    Sm75Stream,
) -> Sm75Status;
type FnP2pPushAllgather4Fp16 = unsafe extern "C" fn(
    *const *mut c_void,
    *const c_void,
    *mut c_void,
    *const *mut u32,
    *mut u32,
    u32,
    i32,
    i32,
    i64,
    Sm75Stream,
) -> Sm75Status;
type FnDflashSumPeerFp16 = unsafe extern "C" fn(
    *const *const c_void,
    *mut c_void,
    i32,
    i64,
    Sm75Stream,
) -> Sm75Status;

// Section 14: v0.2.1-beta3 (Contracts C-201 & C-202)
type FnMoePrefillFusedInt8G128Sm75 = unsafe extern "C" fn(
    *const c_void,
    *const i32,
    *const f32,
    *const i8,
    *const f32,
    *const i8,
    *const f32,
    *mut c_void,
    *mut c_void,
    usize,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnGdnWyPrepAp2CtaSm75 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const f32,
    *const f32,
    *mut f32,
    *mut c_void,
    *mut c_void,
    *const i32,
    *const i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnGdnWyRecurrentO2CtaSm75 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const f32,
    *const f32,
    *mut c_void,
    *mut f32,
    *const i32,
    *const i32,
    *mut f32,
    *const i32,
    i64,
    f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnDensePrefillInt8G128Fp16OutSm75 = unsafe extern "C" fn(
    *const c_void,
    *const i8,
    *const f32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnP2pPairReduceFp16 =
    unsafe extern "C" fn(*mut c_void, *const c_void, i64, Sm75Stream) -> Sm75Status;
type FnP2pPairCopyFp16 =
    unsafe extern "C" fn(*mut c_void, *const c_void, i64, Sm75Stream) -> Sm75Status;
type FnDcp2PairP2pLseFp16Gated = unsafe extern "C" fn(
    *const c_void,
    *const f32,
    *const c_void,
    *const f32,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;

// Section 15: v0.2.1 (Contract C-403)
// QSA Bq=2 Union Planner + Flash PTX & 2-CTA/SM Lossless FP32_EXACT NVFP4 Prefill MoE
type FnQsaPlanBq2UnionBlocks = unsafe extern "C" fn(
    *const i32,
    *const i32,
    i32,
    i32,
    i32,
    *mut i32,
    *mut u8,
    *mut i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaFlashBq2G8Bn32Ptx = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const f32,
    *const f32,
    *const i32,
    *const i32,
    *const u8,
    *const i32,
    *mut c_void,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnMoeNvfp4GateupBm64Fp322Cta = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const f32,
    *mut c_void,
    *const i32,
    *const i32,
    *const i32,
    *const i32,
    *const i32,
    *mut i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnMoeNvfp4Prefill2CtaFp32Sm75 = unsafe extern "C" fn(
    *const c_void,
    *const i32,
    *const f32,
    *const c_void,
    *const c_void,
    *const f32,
    *const c_void,
    *const c_void,
    *const f32,
    *mut c_void,
    *mut c_void,
    usize,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;

// Section 16: v0.2.2-beta9
// Fused FP16 HC prefill, QSA Rev32K indexer, strided/gated MoE/GDN, and split prefill MoE
type FnHcStage1CombineNormInjFp16 = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnHcStage2aDownHmmaFp16 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnHcStage2UpHmmaGateMixFp16 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaIndexerRev32kWorkspaceBytes = unsafe extern "C" fn(i32, i32, *mut u64) -> Sm75Status;
type FnQsaIndexerRev32kTopk512Fp16 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const i32,
    *const c_void,
    *mut i32,
    *mut c_void,
    u64,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnTopkSoftmaxStridedFp16 = unsafe extern "C" fn(
    *const c_void,
    i32,
    *mut c_void,
    *mut i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnSiluAndMulGatedFp16 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    i32,
    *mut c_void,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnSiluMulGatedToInt8G128 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    i32,
    *mut i8,
    *mut c_void,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnGdnConv1dSplitL2normStridedFp16 = unsafe extern "C" fn(
    *const c_void,
    i32,
    *const c_void,
    *const c_void,
    *mut c_void,
    *const i32,
    *const i32,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnGdnRmsnormSigmoidGateStridedFp16 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    i32,
    *const c_void,
    *mut c_void,
    i64,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnGdnFusedSigmoidGatingStridedFp16 = unsafe extern "C" fn(
    *const c_void,
    i32,
    *const f32,
    *const f32,
    *mut f32,
    *mut f32,
    i64,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnMoeNvfp4Prefill2CtaFp32GateupSm75 = unsafe extern "C" fn(
    *const c_void,
    *const i32,
    *const c_void,
    *const c_void,
    *const f32,
    *mut c_void,
    usize,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnMoeNvfp4Prefill2CtaFp32DownSm75 = unsafe extern "C" fn(
    *const f32,
    *const c_void,
    *const c_void,
    *const f32,
    *mut c_void,
    *mut c_void,
    usize,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnMoePrefillFusedGateupSm75 = unsafe extern "C" fn(
    *const c_void,
    *const i32,
    *const c_void,
    *const c_void,
    *const f32,
    *mut c_void,
    usize,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnMoePrefillFusedDownSm75 = unsafe extern "C" fn(
    *const f32,
    *const c_void,
    *const c_void,
    *const f32,
    *mut c_void,
    *mut c_void,
    usize,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnMoePrefillFusedInt8G128GateupSm75 = unsafe extern "C" fn(
    *const c_void,
    *const i32,
    *const i8,
    *const f32,
    *mut c_void,
    usize,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnMoePrefillFusedInt8G128DownSm75 = unsafe extern "C" fn(
    *const f32,
    *const i8,
    *const f32,
    *mut c_void,
    *mut c_void,
    usize,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;

// Section 17: v0.2.2-beta10 QSA Head-Split DCP2 Flash Prefill (Bq=4 & Bq=2)
type FnQsaFlashHeadSplitPtx = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *const f32,
    *const f32,
    *const i32,
    *const i32,
    *const u8,
    *const i32,
    *mut c_void,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;

// Section 18: v0.2.2-beta11 PR #797 Full INT8 Turbo (Pillar A AR, Pillar B QSA, Pillar C-1 HC)
type FnArQuantFp16ToInt8G128 =
    unsafe extern "C" fn(*const c_void, *mut c_void, i64, Sm75Stream) -> Sm75Status;
type FnArDequantInt8G128ToFp16 =
    unsafe extern "C" fn(*const c_void, *mut c_void, i64, Sm75Stream) -> Sm75Status;
type FnP2pPairReduceInt8G128 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut c_void,
    i64,
    Sm75Stream,
) -> Sm75Status;
type FnP2pPushSp4Int8G128 = unsafe extern "C" fn(
    *const *mut c_void,
    *const c_void,
    *mut c_void,
    *const *mut u32,
    *mut u32,
    u32,
    i32,
    i32,
    i64,
    Sm75Stream,
) -> Sm75Status;
type FnQsaCompressStoreInt8Soa = unsafe extern "C" fn(
    *const c_void,
    *const i64,
    *const i64,
    *const i32,
    *mut c_void,
    *const c_void,
    *const i32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    f32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaScorerDp4aInt8Soa = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const i32,
    *const i32,
    *const i32,
    *const f32,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaDequantPool2Int8SoaToFp16 = unsafe extern "C" fn(
    *const c_void,
    *const i32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;
type FnQsaIndexerRev32kInt8SoaSm75 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const i32,
    *const c_void,
    *mut i32,
    *mut c_void,
    u64,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    Sm75Stream,
) -> Sm75Status;
type FnHcStage2aDownImmaSiluSm75 = unsafe extern "C" fn(
    *const i8,
    *const f32,
    *const i8,
    *const f32,
    *mut i8,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    Sm75Stream,
) -> Sm75Status;

/// Dynamically loaded `libvllm_sm75_aot.so` holding verified C-ABI v1 entry points.
pub struct Sm75AotLibrary {
    loaded_path: PathBuf,
    humming_lib_path: Option<PathBuf>,
    abi_version: i32,
    fn_verify_device: FnVerifyDevice,
    fn_topk_softmax: Option<FnTopkSoftmax>,
    fn_dcp_direct: Option<FnDirectDcp>,
    fn_qsa_paged: Option<FnQsaPaged>,
    fn_qsa_merge_splitk: Option<FnQsaMergeSplitk>,
    fn_gdn_pack_qk: Option<FnGdnPackQk>,
    fn_gdn_forward: Option<FnGdnForward>,
    fn_gdn_wu: Option<FnGdnWu>,
    fn_gdn_h: Option<FnGdnH>,
    fn_gdn_o: Option<FnGdnO>,
    fn_humming_gemm: Option<FnHummingGemm>,
    fn_humming_repack: Option<FnHummingRepack>,
    fn_humming_kernel_count: Option<FnHummingKernelCount>,
    fn_flash_attn: Option<FnFlashAttn>,
    fn_hc_expand: Option<FnHcExpand>,
    fn_hc_pre_mix: Option<FnHcPreMix>,
    fn_hc_post_mix: Option<FnHcPostMix>,
    fn_hc_collapse: Option<FnHcCollapse>,
    fn_hc_dynamic_gates: Option<FnHcDynamicGates>,
    fn_ple_engram_gate_fuse: Option<FnPleEngramGateFuse>,
    fn_ple_dilated_conv1d: Option<FnPleDilatedConv1d>,
    fn_qsa_kv_quant_store: Option<FnQsaKvQuantStore>,
    fn_qsa_mqa_indexer: Option<FnQsaMqaIndexer>,
    fn_qsa_persistent_topk: Option<FnQsaPersistentTopk>,
    fn_gdn_causal_conv1d: Option<FnGdnCausalConv1d>,
    fn_gdn_fused_sigmoid_gating: Option<FnGdnFusedSigmoidGating>,
    fn_gdn_state_rollback: Option<FnGdnStateRollback>,
    fn_dflash2_grouped_conv: Option<FnDflash2GroupedConv>,
    fn_p2p_allreduce: Option<FnP2pAllReduce>,
    fn_rmsnorm: Option<FnRmsNorm>,
    fn_fused_add_rmsnorm: Option<FnFusedAddRmsNorm>,
    fn_qk_rmsnorm: Option<FnQkRmsNorm>,
    fn_silu_and_mul: Option<FnSiluAndMul>,
    fn_interleaved_mrope_3d: Option<FnInterleavedMrope3d>,
    fn_argmax: Option<FnArgmax>,
    fn_vit_pos_embed_bilinear: Option<FnVitPosEmbedBilinear>,
    fn_vit_rope_2d: Option<FnVitRope2d>,
    fn_vit_deepstack_inject: Option<FnVitDeepstackInject>,
    fn_vit_layernorm: Option<FnVitLayerNorm>,
    fn_vit_bias_act: Option<FnVitBiasAct>,
    fn_embedding_lookup_hc: Option<FnEmbeddingLookupHc>,
    fn_hc_combine_norm: Option<FnHcCombineNorm>,
    fn_hc_silu_div: Option<FnHcSiluDiv>,
    fn_hc_gate_mix: Option<FnHcGateMix>,
    fn_ple_gate: Option<FnPleGate>,
    fn_ple_dilated_conv_add: Option<FnPleDilatedConvAdd>,
    fn_gdn_split_l2norm: Option<FnGdnSplitL2norm>,
    fn_gdn_rmsnorm_silu_gate: Option<FnGdnRmsnormSiluGate>,
    fn_gdn_rmsnorm_sigmoid_gate: Option<FnGdnRmsnormSiluGate>,
    fn_qsa_split_qgate: Option<FnQsaSplitQgate>,
    fn_qsa_neox_partial_rope: Option<FnQsaNeoxPartialRope>,
    fn_moe_align_ep_tokens: Option<FnMoeAlignEpTokens>,
    fn_moe_scatter_add_shared: Option<FnMoeScatterAddShared>,
    fn_argmax_with_val: Option<FnArgmaxWithVal>,
    fn_fp8_dequant_f16: Option<FnFp8DequantF16>,
    fn_gdn_chunk_local_cumsum: Option<FnGdnChunkLocalCumsum>,
    fn_qsa_relu_sum_4heads: Option<FnQsaReluSum4Heads>,
    fn_qsa_dequant_kv_range: Option<FnQsaDequantKvRange>,
    fn_qsa_prefill_softmax_mask: Option<FnQsaPrefillSoftmaxMask>,
    fn_qsa_online_softmax_update: Option<FnQsaOnlineSoftmaxUpdate>,
    fn_qsa_prefill_finalize_gate: Option<FnQsaPrefillFinalizeGate>,
    fn_moe_align_ep_compact: Option<FnMoeAlignEpCompact>,
    fn_moe_gather_compact: Option<FnMoeGatherCompact>,
    fn_silu_and_mul_compact: Option<FnSiluAndMulCompact>,
    fn_moe_scatter_add_compact: Option<FnMoeScatterAddCompact>,
    fn_humming_select_block_m: Option<FnHummingSelectBlockM>,
    fn_humming_gemm_bm: Option<FnHummingGemmBm>,
    fn_gdn_forward_indexed: Option<FnGdnForwardIndexed>,
    fn_p2p_allreduce_hc_combine_norm: Option<FnP2pAllReduceHcCombineNorm>,
    fn_p2p_allreduce_fp32: Option<FnP2pAllReduceFp32>,
    fn_p2p_allgather_fp16: Option<FnP2pAllGatherFp16>,
    fn_fp16_gemv_nt: Option<FnFp16GemvNt>,
    fn_vocab_parallel_embed_hc: Option<FnVocabParallelEmbedHc>,
    fn_topk_vocab_fp16: Option<FnTopkVocabFp16>,
    fn_apply_rep_penalty_and_sample: Option<FnApplyRepPenaltyAndSample>,
    fn_qsa_dcp_localize_packed: Option<FnQsaDcpLocalizePacked>,
    fn_qsa_dcp_gate_f32_to_f16: Option<FnQsaDcpGateF32ToF16>,
    fn_gdn_spec_verify: Option<FnGdnSpecVerify>,
    fn_gdn_causal_conv1d_spec: Option<FnGdnCausalConv1dSpec>,
    fn_ple_dilated_conv_spec: Option<FnPleDilatedConvSpec>,
    fn_dflash2_dynamic_grouped_conv: Option<FnDflash2DynamicGroupedConv>,
    fn_dflash2_residual_rmsnorm_f32: Option<FnDflash2ResidualRmsNormF32>,
    fn_dflash2_kv_ring_store: Option<FnDflash2KvRingStore>,
    fn_dflash2_swa_attn: Option<FnDflash2SwaAttn>,
    fn_dflash2_candidate_edge_partial: Option<FnDflash2CandidateEdgePartial>,
    fn_qsa_compress_store: Option<FnQsaCompressStore>,
    fn_qsa_mqa_paged_decode: Option<FnQsaMqaPagedDecode>,
    fn_qsa_expand_block_indices: Option<FnQsaExpandBlockIndices>,
    fn_hc_down_inj_silu_gemv: Option<FnHcDownInjSiluGemv>,
    fn_hc_up_gate_mix_gemv: Option<FnHcUpGateMixGemv>,
    fn_dcp_direct_gated_fp16: Option<FnDirectDcpGatedFp16>,
    fn_qsa_topk_fast: Option<FnQsaTopkFast>,
    fn_copy_strided_rows_fp16: Option<FnCopyStridedRowsFp16>,
    fn_vocab_row_lse_fp16: Option<FnVocabRowLseFp16>,
    fn_dflash2_dynamic_grouped_conv_scaled: Option<FnDflash2DynamicGroupedConvScaled>,
    fn_dflash2_residual_rmsnorm_bf16_f32: Option<FnDflash2ResidualRmsNormBf16F32>,
    fn_dflash2_swa_attn_scaled: Option<FnDflash2SwaAttnScaled>,
    fn_dflash2_mlp_encode_bf16: Option<FnDflash2MlpEncodeBf16>,
    fn_dflash2_mlp_sync_scales: Option<FnDflash2MlpSyncScales>,
    fn_dflash2_all_edges_partial: Option<FnDflash2AllEdgesPartial>,
    fn_p2p_dma_allgather_fp16: Option<FnP2pDmaAllGatherFp16>,
    fn_p2p_dma_reducescatter_fp16: Option<FnP2pDmaReduceScatterFp16>,
    fn_humming_gemm_int8_group128: Option<FnHummingGemmInt8Group128>,
    fn_humming_int8_kernel_count: Option<FnHummingInt8KernelCount>,
    fn_humming_register_int8_fallback: Option<FnHummingRegisterInt8Fallback>,
    fn_int8_gemv_w8a8_group128: Option<FnInt8GemvW8a8Group128>,
    fn_int8_gemv_w8a16_group128: Option<FnInt8GemvW8a16Group128>,
    fn_quantize_dynamic_group128_fp16_to_int8: Option<FnQuantizeDynamicGroup128Fp16ToInt8>,
    fn_rmsnorm_to_int8_g128: Option<FnRmsnormToInt8G128>,
    fn_hc_mix_to_int8_g128: Option<FnHcMixToInt8G128>,
    fn_silu_mul_to_int8_g128: Option<FnSiluMulToInt8G128>,
    fn_int8_repack_flat_weight: Option<FnInt8RepackFlatWeight>,
    fn_hc_down_inj_gemv_w8a16: Option<FnHcDownInjGemvW8a16>,
    fn_hc_up_gate_mix_gemv_w8a16: Option<FnHcUpGateMixGemvW8a16>,
    fn_hc_combine_norm_to_int8_g128: Option<FnHcCombineNormToInt8G128>,
    fn_hc_silu_div_to_int8_g128: Option<FnHcSiluDivToInt8G128>,
    fn_fused_qknorm_rope_kv_store: Option<FnFusedQkNormRopeKvStore>,
    fn_gdn_wy_prep_ap_fp16: Option<FnGdnWyPrepApFp16>,
    fn_gdn_wy_recurrent_o_fp16: Option<FnGdnWyRecurrentOFp16>,
    fn_fa2_d256_paged_prefill_fp16: Option<FnFa2D256PagedPrefillFp16>,
    fn_nvfp4_repack_vec4: Option<FnNvfp4RepackVec4>,
    fn_skinny_moe_nvfp4_w13_swiglu: Option<FnSkinnyMoeNvfp4W13Swiglu>,
    fn_skinny_moe_nvfp4_w2_shared_reduce: Option<FnSkinnyMoeNvfp4W2SharedReduce>,
    fn_transposed_tc_gemm_fp16_m2_8: Option<FnTransposedTcGemmFp16M28>,
    fn_transposed_tc_gemm_int8_g128_m2_8: Option<FnTransposedTcGemmInt8G128M28>,
    fn_qsa_union_page_verify_m2_8: Option<FnQsaUnionPageVerifyM28>,
    fn_qsa_scorer_hmma_m16n8k8: Option<FnQsaScorerHmmaM16n8k8>,
    fn_p2p_top1_reduce_fp16: Option<FnP2pTop1ReduceFp16>,
    fn_p2p_spec_selector_graph: Option<FnP2pSpecSelectorGraph>,
    fn_lm_head_int4_qpn4_certify_fp16: Option<FnLmHeadInt4Qpn4CertifyFp16>,
    fn_mtp_advance_draft_step: Option<FnMtpAdvanceDraftStep>,
    fn_mtp_sync_compact: Option<FnMtpSyncCompact>,
    fn_lm_head_hot_vocab_nvfp4: Option<FnLmHeadHotVocabNvfp4>,
    fn_skinny_moe_int8_g128_w8a16: Option<FnSkinnyMoeInt8G128W8a16>,
    fn_moe_scatter_add_weighted_compact_fp16: Option<FnMoeScatterAddWeightedCompactFp16>,
    fn_fa2_d256_paged_prefill_lse_fp16: Option<FnFa2D256PagedPrefillLseFp16>,
    fn_p2p_allreduce_fp32_hier: Option<FnP2pAllReduceFp32Hier>,
    fn_p2p_allgather_fp16_hier: Option<FnP2pAllGatherFp16Hier>,
    fn_p2p_sm_uva_canary: Option<FnP2pSmUvaCanary>,
    fn_quantize_per_row_i8_fp16: Option<FnQuantizePerRowI8Fp16>,
    fn_dequant_i32_per_row_col_to_fp16: Option<FnDequantI32PerRowColToFp16>,
    fn_p2p_tp4_direct_rs_push4_fp16: Option<FnP2pTp4DirectRsPush4Fp16>,
    fn_p2p_hier_pix_node_ar_fp16: Option<FnP2pHierPixNodeArFp16>,
    fn_p2p_ar_postnorm_res_prenorm_fp16: Option<FnP2pArPostnormResPrenormFp16>,
    fn_qsa_indexer_causal_scores_fp16: Option<FnQsaIndexerCausalScoresFp16>,
    fn_fa2_d128_paged_prefill_fp16: Option<FnFa2D128PagedPrefillFp16>,
    fn_fa2_d128_decode_fp16: Option<FnFa2D128DecodeFp16>,
    fn_nvfp4_embedding_lookup_fp16: Option<FnNvfp4EmbeddingLookupFp16>,
    fn_muse_qknorm_rope_kv_store_fp16: Option<FnMuseQknormRopeKvStoreFp16>,
    fn_muse_sigmoid_gate_mul_strided_fp16: Option<FnMuseSigmoidGateMulStridedFp16>,
    fn_muse_postnorm_res_prenorm_fp16: Option<FnMusePostnormResPrenormFp16>,
    fn_softcap_logits_fp32: Option<FnSoftcapLogitsFp32>,
    fn_qsa_plan_direct_bq4_dcp2: Option<FnQsaPlanDirectBq4Dcp2>,
    fn_qsa_flash_bq4_g8_bn32_ptx: Option<FnQsaFlashBq4G8Bn32Ptx>,
    fn_qsa_indexer_causal_smem_fp16out: Option<FnQsaIndexerCausalSmemFp16Out>,
    fn_qsa_topk512_2pass_sorted: Option<FnQsaTopk5122PassSorted>,
    fn_dcp2_a2a_lse_reduce_fp16_gated: Option<FnDcp2A2aLseReduceFp16Gated>,
    fn_gdn_conv1d_split_l2norm_fp16: Option<FnGdnConv1dSplitL2normFp16>,
    fn_hc_stage1_norm_int8_inj_sm75: Option<FnHcStage1NormInt8InjSm75>,
    fn_hc_stage2_up_imma_gate_mix_sm75: Option<FnHcStage2UpImmaGateMixSm75>,
    fn_moe_prefill_fused_sm75: Option<FnMoePrefillFusedSm75>,
    fn_p2p_push_reducescatter4_fp16: Option<FnP2pPushReducescatter4Fp16>,
    fn_p2p_push_allgather4_fp16: Option<FnP2pPushAllgather4Fp16>,
    fn_dflash_sum_peer_fp16: Option<FnDflashSumPeerFp16>,
    fn_moe_prefill_fused_int8_g128_sm75: Option<FnMoePrefillFusedInt8G128Sm75>,
    fn_gdn_wy_prep_ap_2cta_sm75: Option<FnGdnWyPrepAp2CtaSm75>,
    fn_gdn_wy_recurrent_o_2cta_sm75: Option<FnGdnWyRecurrentO2CtaSm75>,
    fn_dense_prefill_int8_g128_fp16out_sm75: Option<FnDensePrefillInt8G128Fp16OutSm75>,
    fn_p2p_pair_reduce_fp16: Option<FnP2pPairReduceFp16>,
    fn_p2p_pair_copy_fp16: Option<FnP2pPairCopyFp16>,
    fn_dcp2_pair_p2p_lse_fp16_gated: Option<FnDcp2PairP2pLseFp16Gated>,
    fn_qsa_plan_bq2_union_blocks: Option<FnQsaPlanBq2UnionBlocks>,
    fn_qsa_flash_bq2_g8_bn32_ptx: Option<FnQsaFlashBq2G8Bn32Ptx>,
    fn_moe_nvfp4_gateup_bm64_fp32_2cta: Option<FnMoeNvfp4GateupBm64Fp322Cta>,
    fn_moe_nvfp4_prefill_2cta_fp32_sm75: Option<FnMoeNvfp4Prefill2CtaFp32Sm75>,
    fn_hc_stage1_combine_norm_inj_fp16: Option<FnHcStage1CombineNormInjFp16>,
    fn_hc_stage2a_down_hmma_fp16: Option<FnHcStage2aDownHmmaFp16>,
    fn_hc_stage2_up_hmma_gate_mix_fp16: Option<FnHcStage2UpHmmaGateMixFp16>,
    fn_qsa_indexer_rev32k_workspace_bytes: Option<FnQsaIndexerRev32kWorkspaceBytes>,
    fn_qsa_indexer_rev32k_topk512_fp16: Option<FnQsaIndexerRev32kTopk512Fp16>,
    fn_topk_softmax_strided_fp16: Option<FnTopkSoftmaxStridedFp16>,
    fn_silu_and_mul_gated_fp16: Option<FnSiluAndMulGatedFp16>,
    fn_silu_mul_gated_to_int8_g128: Option<FnSiluMulGatedToInt8G128>,
    fn_gdn_conv1d_split_l2norm_strided_fp16: Option<FnGdnConv1dSplitL2normStridedFp16>,
    fn_gdn_rmsnorm_sigmoid_gate_strided_fp16: Option<FnGdnRmsnormSigmoidGateStridedFp16>,
    fn_gdn_fused_sigmoid_gating_strided_fp16: Option<FnGdnFusedSigmoidGatingStridedFp16>,
    fn_moe_nvfp4_prefill_2cta_fp32_gateup_sm75: Option<FnMoeNvfp4Prefill2CtaFp32GateupSm75>,
    fn_moe_nvfp4_prefill_2cta_fp32_down_sm75: Option<FnMoeNvfp4Prefill2CtaFp32DownSm75>,
    fn_moe_prefill_fused_gateup_sm75: Option<FnMoePrefillFusedGateupSm75>,
    fn_moe_prefill_fused_down_sm75: Option<FnMoePrefillFusedDownSm75>,
    fn_moe_prefill_fused_int8_g128_gateup_sm75: Option<FnMoePrefillFusedInt8G128GateupSm75>,
    fn_moe_prefill_fused_int8_g128_down_sm75: Option<FnMoePrefillFusedInt8G128DownSm75>,
    fn_qsa_flash_bq4_g8_bn32_headsplit_ptx: Option<FnQsaFlashHeadSplitPtx>,
    fn_qsa_flash_bq2_g8_bn32_headsplit_ptx: Option<FnQsaFlashHeadSplitPtx>,
    fn_ar_quant_fp16_to_int8_g128: Option<FnArQuantFp16ToInt8G128>,
    fn_ar_dequant_int8_g128_to_fp16: Option<FnArDequantInt8G128ToFp16>,
    fn_p2p_pair_reduce_int8_g128_to_int8_g128: Option<FnP2pPairReduceInt8G128>,
    fn_p2p_pair_reduce_int8_g128_to_fp16: Option<FnP2pPairReduceInt8G128>,
    fn_p2p_push_reducescatter4_int8_g128: Option<FnP2pPushSp4Int8G128>,
    fn_p2p_push_allgather4_int8_g128: Option<FnP2pPushSp4Int8G128>,
    fn_qsa_compress_store_int8_soa: Option<FnQsaCompressStoreInt8Soa>,
    fn_qsa_scorer_dp4a_int8_soa: Option<FnQsaScorerDp4aInt8Soa>,
    fn_qsa_dequant_pool2_int8_soa_to_fp16: Option<FnQsaDequantPool2Int8SoaToFp16>,
    fn_qsa_indexer_rev32k_int8_soa_sm75: Option<FnQsaIndexerRev32kInt8SoaSm75>,
    fn_hc_stage2a_down_imma_silu_sm75: Option<FnHcStage2aDownImmaSiluSm75>,
    // Kept last and intentionally never dlclose()d: unloading CUDA fatbin DSOs during process
    // teardown races with CUDA runtime/driver atexit handlers and causes SIGSEGV (exit=139).
    _humming_lib: Option<std::mem::ManuallyDrop<Library>>,
    _lib: std::mem::ManuallyDrop<Library>,
}

// SAFETY: `libloading::Library` keeps the shared object mapped, and all loaded C-ABI
// CUDA kernel launchers are stateless function pointers safe to call from multiple
// GPU worker threads with independent CUDA streams.
unsafe impl Send for Sm75AotLibrary {}
unsafe impl Sync for Sm75AotLibrary {}

impl std::fmt::Debug for Sm75AotLibrary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sm75AotLibrary")
            .field("loaded_path", &self.loaded_path)
            .field("humming_lib_path", &self.humming_lib_path)
            .field("abi_version", &self.abi_version)
            .field("missing_symbols", &self.missing_symbols().len())
            .finish()
    }
}

#[inline]
fn check_status(status: Sm75Status, op: &'static str) -> Result<()> {
    if status == SM75_OK {
        Ok(())
    } else {
        Err(Sm75Error::AotKernel { status, op })
    }
}

#[inline]
fn load_opt<T: Copy>(lib: &Library, sym: &[u8]) -> Option<T> {
    // SAFETY: Caller supplies matching C-ABI function pointer type and NUL-terminated symbol name.
    unsafe { lib.get::<T>(sym).ok().map(|s| *s) }
}

impl Sm75AotLibrary {
    /// Ordered search path candidates for `libvllm_sm75_aot.so`, honoring an optional explicit
    /// path override first, then `SM75_AOT_LIB_PATH`, then executable directory and standard paths.
    pub fn search_candidates_with_override(aot_override: Option<&Path>) -> Vec<PathBuf> {
        let mut candidates = Vec::with_capacity(5);
        if let Some(p) = aot_override {
            if !p.as_os_str().is_empty() {
                candidates.push(p.to_path_buf());
            }
        }
        if let Ok(env_path) = std::env::var("SM75_AOT_LIB_PATH") {
            let trimmed = env_path.trim();
            if !trimmed.is_empty() {
                candidates.push(PathBuf::from(trimmed));
            }
        }
        if let Ok(exe_path) = std::env::current_exe() {
            if let Some(exe_dir) = exe_path.parent() {
                candidates.push(exe_dir.join("libvllm_sm75_aot.so"));
            }
        }
        candidates.push(PathBuf::from("/usr/local/lib/libvllm_sm75_aot.so"));
        candidates.push(PathBuf::from("./libvllm_sm75_aot.so"));
        candidates
    }

    /// Ordered search path candidates for `libvllm_sm75_aot.so`.
    pub fn search_candidates() -> Vec<PathBuf> {
        Self::search_candidates_with_override(None)
    }

    /// Ordered search path candidates for companion `libhumming_sm75_aot.so`, accepting an optional
    /// explicit override first, then `SM75_HUMMING_LIB_PATH`, then legacy `SM75_HUMMING_AOT_LIB_PATH`.
    pub fn humming_search_candidates_with_override(
        aot_path: &Path,
        humming_override: Option<&Path>,
    ) -> Vec<PathBuf> {
        let mut candidates = Vec::with_capacity(6);
        if let Some(p) = humming_override {
            if !p.as_os_str().is_empty() {
                candidates.push(p.to_path_buf());
            }
        }
        for env_key in ["SM75_HUMMING_LIB_PATH", "SM75_HUMMING_AOT_LIB_PATH"] {
            if let Ok(env_path) = std::env::var(env_key) {
                let trimmed = env_path.trim();
                if !trimmed.is_empty() {
                    let pb = PathBuf::from(trimmed);
                    if !candidates.contains(&pb) {
                        candidates.push(pb);
                    }
                }
            }
        }
        if let Some(parent) = aot_path.parent() {
            if !parent.as_os_str().is_empty() {
                candidates.push(parent.join("libhumming_sm75_aot.so"));
            }
        }
        candidates.push(PathBuf::from("/usr/local/lib/libhumming_sm75_aot.so"));
        candidates.push(PathBuf::from("./libhumming_sm75_aot.so"));
        candidates
    }

    /// Ordered search path candidates for companion `libhumming_sm75_aot.so`.
    pub fn humming_search_candidates(aot_path: &Path) -> Vec<PathBuf> {
        Self::humming_search_candidates_with_override(aot_path, None)
    }

    /// Load `libvllm_sm75_aot.so` using optional explicit AOT/Humming path overrides.
    pub fn load_default_with_overrides(
        aot_override: Option<&Path>,
        humming_override: Option<&Path>,
    ) -> Result<Self> {
        let candidates = Self::search_candidates_with_override(aot_override);
        let mut errors = Vec::new();
        for candidate in candidates {
            match Self::load_from_path_with_humming_override(&candidate, humming_override) {
                Ok(lib) => return Ok(lib),
                Err(e) => errors.push(format!("{}: {}", candidate.display(), e)),
            }
        }
        Err(Sm75Error::Loader(format!(
            "failed to load libvllm_sm75_aot.so from all candidates: [{}]",
            errors.join("; ")
        )))
    }

    /// Load `libvllm_sm75_aot.so` using the canonical search order and verify ABI v1.
    pub fn load_default() -> Result<Self> {
        Self::load_default_with_overrides(None, None)
    }

    /// Load `libvllm_sm75_aot.so` from an explicit path and verify `sm75_aot_abi_version() == 1`.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self> {
        Self::load_from_path_with_humming_override(path, None)
    }

    /// Load `libvllm_sm75_aot.so` from an explicit path with an optional Humming library override.
    pub fn load_from_path_with_humming_override(
        path: impl AsRef<Path>,
        humming_override: Option<&Path>,
    ) -> Result<Self> {
        let path_ref = path.as_ref();
        // SAFETY: Opening a dynamic library with `libloading::Library::new`.
        let lib = unsafe { Library::new(path_ref) }.map_err(|e| {
            Sm75Error::Loader(format!(
                "dlopen({}) failed: {}",
                path_ref.display(),
                e
            ))
        })?;

        let fn_abi_version: FnAbiVersion = unsafe {
            *lib.get::<FnAbiVersion>(b"sm75_aot_abi_version\0")
                .map_err(|e| {
                    Sm75Error::Loader(format!(
                        "missing required symbol sm75_aot_abi_version in {}: {}",
                        path_ref.display(),
                        e
                    ))
                })?
        };
        let abi_version = unsafe { fn_abi_version() };
        if abi_version != SM75_AOT_ABI_VERSION {
            return Err(Sm75Error::Loader(format!(
                "AOT ABI mismatch in {}: got {}, expected {}",
                path_ref.display(),
                abi_version,
                SM75_AOT_ABI_VERSION
            )));
        }

        let fn_verify_device: FnVerifyDevice = unsafe {
            *lib.get::<FnVerifyDevice>(b"sm75_aot_verify_device\0")
                .map_err(|e| {
                    Sm75Error::Loader(format!(
                        "missing required symbol sm75_aot_verify_device in {}: {}",
                        path_ref.display(),
                        e
                    ))
                })?
        };

        let mut fn_humming_gemm: Option<FnHummingGemm> = load_opt(&lib, b"sm75_humming_gemm\0");
        let mut fn_humming_gemm_bm: Option<FnHummingGemmBm> =
            load_opt(&lib, b"sm75_humming_gemm_bm\0");
        let mut fn_humming_select_block_m: Option<FnHummingSelectBlockM> =
            load_opt(&lib, b"sm75_humming_select_block_m\0");
        let mut fn_humming_repack: Option<FnHummingRepack> =
            load_opt(&lib, b"sm75_humming_repack_weight\0");
        let mut fn_humming_kernel_count: Option<FnHummingKernelCount> =
            load_opt(&lib, b"sm75_humming_registered_kernel_count\0");
        let mut fn_humming_gemm_int8_group128: Option<FnHummingGemmInt8Group128> =
            load_opt(&lib, b"sm75_humming_gemm_int8_group128\0");
        let mut fn_humming_int8_kernel_count: Option<FnHummingInt8KernelCount> =
            load_opt(&lib, b"sm75_humming_int8_registered_kernel_count\0");
        let mut fn_humming_register_int8_fallback: Option<FnHummingRegisterInt8Fallback> =
            load_opt(&lib, b"sm75_humming_register_int8_fallback_kernel\0");
        let mut humming_lib: Option<Library> = None;
        let mut humming_lib_path: Option<PathBuf> = None;

        for cand in Self::humming_search_candidates_with_override(path_ref, humming_override) {
            if cand.as_path() == path_ref || !cand.is_file() {
                continue;
            }
            // SAFETY: Opening companion Humming AOT shared library with matching C-ABI v1 symbols.
            if let Ok(hlib) = unsafe { Library::new(&cand) } {
                let h_cnt_fn: Option<FnHummingKernelCount> =
                    load_opt(&hlib, b"sm75_humming_registered_kernel_count\0");
                let h_gemm_fn: Option<FnHummingGemm> = load_opt(&hlib, b"sm75_humming_gemm\0");
                let h_gemm_bm_fn: Option<FnHummingGemmBm> =
                    load_opt(&hlib, b"sm75_humming_gemm_bm\0");
                let h_select_bm_fn: Option<FnHummingSelectBlockM> =
                    load_opt(&hlib, b"sm75_humming_select_block_m\0");
                let h_repack_fn: Option<FnHummingRepack> =
                    load_opt(&hlib, b"sm75_humming_repack_weight\0");
                let h_int8_gemm_fn: Option<FnHummingGemmInt8Group128> =
                    load_opt(&hlib, b"sm75_humming_gemm_int8_group128\0");
                let h_int8_cnt_fn: Option<FnHummingInt8KernelCount> =
                    load_opt(&hlib, b"sm75_humming_int8_registered_kernel_count\0");
                let h_int8_reg_fn: Option<FnHummingRegisterInt8Fallback> =
                    load_opt(&hlib, b"sm75_humming_register_int8_fallback_kernel\0");
                let count = h_cnt_fn.map(|f| unsafe { f() }).unwrap_or(0);
                let int8_count = h_int8_cnt_fn.map(|f| unsafe { f() }).unwrap_or(0);
                let has_fp_humming = count > 0 && h_gemm_fn.is_some();
                let has_int8_humming = int8_count > 0 && h_int8_gemm_fn.is_some();
                if has_fp_humming || has_int8_humming {
                    if has_fp_humming {
                        fn_humming_gemm = h_gemm_fn;
                        fn_humming_gemm_bm = h_gemm_bm_fn;
                        fn_humming_select_block_m = h_select_bm_fn;
                        if h_repack_fn.is_some() {
                            fn_humming_repack = h_repack_fn;
                        }
                        fn_humming_kernel_count = h_cnt_fn;
                    }
                    if h_int8_gemm_fn.is_some()
                        && (int8_count > 0 || fn_humming_gemm_int8_group128.is_none())
                    {
                        fn_humming_gemm_int8_group128 = h_int8_gemm_fn;
                        fn_humming_int8_kernel_count = h_int8_cnt_fn;
                        fn_humming_register_int8_fallback = h_int8_reg_fn;
                    }
                    humming_lib_path = Some(cand);
                    humming_lib = Some(hlib);
                    break;
                }
            }
        }

        Ok(Self {
            loaded_path: path_ref.to_path_buf(),
            humming_lib_path,
            abi_version,
            fn_verify_device,
            fn_topk_softmax: load_opt(&lib, b"sm75_topk_softmax_token_alpha\0"),
            fn_dcp_direct: load_opt(&lib, b"sm75_dcp_direct_a2a_lse_reduce\0"),
            fn_qsa_paged: load_opt(&lib, b"sm75_qsa_paged_wmma\0"),
            fn_qsa_merge_splitk: load_opt(&lib, b"sm75_qsa_merge_splitk\0"),
            fn_gdn_pack_qk: load_opt(&lib, b"sm75_gdn_pack_qk_fp16\0"),
            fn_gdn_forward: load_opt(&lib, b"sm75_gdn_forward_fp16\0"),
            fn_gdn_wu: load_opt(&lib, b"gdn_wu_fp16\0"),
            fn_gdn_h: load_opt(&lib, b"gdn_h_fp16\0"),
            fn_gdn_o: load_opt(&lib, b"gdn_o_fp16\0"),
            fn_humming_gemm,
            fn_humming_repack,
            fn_humming_kernel_count,
            fn_flash_attn: load_opt(&lib, b"sm75_flash_attn_forward\0"),
            fn_hc_expand: load_opt(&lib, b"sm75_hc_expand_streams_fp16\0"),
            fn_hc_pre_mix: load_opt(&lib, b"sm75_hc_pre_mix_fp16\0"),
            fn_hc_post_mix: load_opt(&lib, b"sm75_hc_post_mix_fp16\0"),
            fn_hc_collapse: load_opt(&lib, b"sm75_hc_collapse_streams_fp16\0"),
            fn_hc_dynamic_gates: load_opt(&lib, b"sm75_hc_dynamic_gates_fp16\0"),
            fn_ple_engram_gate_fuse: load_opt(&lib, b"sm75_ple_engram_gate_fuse_fp16\0"),
            fn_ple_dilated_conv1d: load_opt(&lib, b"sm75_ple_dilated_conv1d_fp16\0"),
            fn_qsa_kv_quant_store: load_opt(&lib, b"sm75_qsa_kv_quant_store\0"),
            fn_qsa_mqa_indexer: load_opt(&lib, b"sm75_qsa_mqa_indexer_fp16\0"),
            fn_qsa_persistent_topk: load_opt(&lib, b"sm75_qsa_persistent_topk\0"),
            fn_gdn_causal_conv1d: load_opt(&lib, b"sm75_gdn_causal_conv1d_fp16\0"),
            fn_gdn_fused_sigmoid_gating: load_opt(&lib, b"sm75_gdn_fused_sigmoid_gating\0"),
            fn_gdn_state_rollback: load_opt(&lib, b"sm75_gdn_state_rollback\0"),
            fn_dflash2_grouped_conv: load_opt(&lib, b"sm75_dflash2_grouped_conv_fp16\0"),
            fn_p2p_allreduce: load_opt(&lib, b"sm75_p2p_allreduce_fp16_residual_rmsnorm\0"),
            fn_rmsnorm: load_opt(&lib, b"sm75_rmsnorm_fp16\0"),
            fn_fused_add_rmsnorm: load_opt(&lib, b"sm75_fused_add_rmsnorm_fp16\0"),
            fn_qk_rmsnorm: load_opt(&lib, b"sm75_qk_rmsnorm_fp16\0"),
            fn_silu_and_mul: load_opt(&lib, b"sm75_silu_and_mul_fp16\0"),
            fn_interleaved_mrope_3d: load_opt(&lib, b"sm75_interleaved_mrope_3d_fp16\0"),
            fn_argmax: load_opt(&lib, b"sm75_argmax_fp16\0"),
            fn_vit_pos_embed_bilinear: load_opt(&lib, b"sm75_vit_pos_embed_bilinear_fp16\0"),
            fn_vit_rope_2d: load_opt(&lib, b"sm75_vit_rope_2d_fp16\0"),
            fn_vit_deepstack_inject: load_opt(&lib, b"sm75_vit_deepstack_inject_fp16\0"),
            fn_vit_layernorm: load_opt(&lib, b"sm75_vit_layernorm_fp16\0"),
            fn_vit_bias_act: load_opt(&lib, b"sm75_vit_bias_act_fp16\0"),
            fn_embedding_lookup_hc: load_opt(&lib, b"sm75_embedding_lookup_hc_fp16\0"),
            fn_hc_combine_norm: load_opt(&lib, b"sm75_hc_combine_norm_fp16\0"),
            fn_hc_silu_div: load_opt(&lib, b"sm75_hc_silu_div_fp16\0"),
            fn_hc_gate_mix: load_opt(&lib, b"sm75_hc_gate_mix_fp16\0"),
            fn_ple_gate: load_opt(&lib, b"sm75_ple_gate_fp16\0"),
            fn_ple_dilated_conv_add: load_opt(&lib, b"sm75_ple_dilated_conv_add_fp16\0"),
            fn_gdn_split_l2norm: load_opt(&lib, b"sm75_gdn_split_l2norm_fp16\0"),
            fn_gdn_rmsnorm_silu_gate: load_opt(&lib, b"sm75_gdn_rmsnorm_silu_gate_fp16\0"),
            fn_gdn_rmsnorm_sigmoid_gate: load_opt(&lib, b"sm75_gdn_rmsnorm_sigmoid_gate_fp16\0"),
            fn_qsa_split_qgate: load_opt(&lib, b"sm75_qsa_split_qgate_fp16\0"),
            fn_qsa_neox_partial_rope: load_opt(&lib, b"sm75_qsa_neox_partial_rope_fp16\0"),
            fn_moe_align_ep_tokens: load_opt(&lib, b"sm75_moe_align_ep_tokens\0"),
            fn_moe_scatter_add_shared: load_opt(&lib, b"sm75_moe_scatter_add_shared_fp16\0"),
            fn_argmax_with_val: load_opt(&lib, b"sm75_argmax_with_val_fp16\0"),
            fn_fp8_dequant_f16: load_opt(&lib, b"sm75_fp8_dequant_f16\0"),
            fn_gdn_chunk_local_cumsum: load_opt(&lib, b"sm75_gdn_chunk_local_cumsum_fp32\0"),
            fn_qsa_relu_sum_4heads: load_opt(&lib, b"sm75_qsa_relu_sum_4heads_fp16\0"),
            fn_qsa_dequant_kv_range: load_opt(&lib, b"sm75_qsa_dequant_kv_range_fp16\0"),
            fn_qsa_prefill_softmax_mask: load_opt(&lib, b"sm75_qsa_prefill_softmax_mask_fp16\0"),
            fn_qsa_online_softmax_update: load_opt(&lib, b"sm75_qsa_online_softmax_update_fp32\0"),
            fn_qsa_prefill_finalize_gate: load_opt(&lib, b"sm75_qsa_prefill_finalize_gate_fp16\0"),
            fn_moe_align_ep_compact: load_opt(&lib, b"sm75_moe_align_ep_compact\0"),
            fn_moe_gather_compact: load_opt(&lib, b"sm75_moe_gather_compact_fp16\0"),
            fn_silu_and_mul_compact: load_opt(&lib, b"sm75_silu_and_mul_compact_fp16\0"),
            fn_moe_scatter_add_compact: load_opt(&lib, b"sm75_moe_scatter_add_compact_fp16\0"),
            fn_humming_select_block_m,
            fn_humming_gemm_bm,
            fn_gdn_forward_indexed: load_opt(&lib, b"sm75_gdn_forward_indexed_fp16\0"),
            fn_p2p_allreduce_hc_combine_norm: load_opt(
                &lib,
                b"sm75_p2p_allreduce_hc_combine_norm_fp16\0",
            ),
            fn_p2p_allreduce_fp32: load_opt(&lib, b"sm75_p2p_allreduce_fp32\0"),
            fn_p2p_allgather_fp16: load_opt(&lib, b"sm75_p2p_allgather_fp16\0"),
            fn_fp16_gemv_nt: load_opt(&lib, b"sm75_fp16_gemv_nt\0"),
            fn_vocab_parallel_embed_hc: load_opt(&lib, b"sm75_vocab_parallel_embed_hc_fp16\0"),
            fn_topk_vocab_fp16: load_opt(&lib, b"sm75_topk_vocab_fp16\0"),
            fn_apply_rep_penalty_and_sample: load_opt(
                &lib,
                b"sm75_apply_rep_penalty_and_sample_fp16\0",
            ),
            fn_qsa_dcp_localize_packed: load_opt(&lib, b"sm75_qsa_dcp_localize_packed_i32\0"),
            fn_qsa_dcp_gate_f32_to_f16: load_opt(&lib, b"sm75_qsa_dcp_gate_f32_to_f16\0"),
            fn_gdn_spec_verify: load_opt(&lib, b"sm75_gdn_spec_verify_fp16\0"),
            fn_gdn_causal_conv1d_spec: load_opt(&lib, b"sm75_gdn_causal_conv1d_spec_fp16\0"),
            fn_ple_dilated_conv_spec: load_opt(&lib, b"sm75_ple_dilated_conv_spec_fp16\0"),
            fn_dflash2_dynamic_grouped_conv: load_opt(
                &lib,
                b"sm75_dflash2_dynamic_grouped_conv_fp16\0",
            ),
            fn_dflash2_residual_rmsnorm_f32: load_opt(&lib, b"sm75_dflash2_residual_rmsnorm_f32\0"),
            fn_dflash2_kv_ring_store: load_opt(&lib, b"sm75_dflash2_kv_ring_store_fp16\0"),
            fn_dflash2_swa_attn: load_opt(&lib, b"sm75_dflash2_swa_attn_fp16\0"),
            fn_dflash2_candidate_edge_partial: load_opt(
                &lib,
                b"sm75_dflash2_candidate_edge_partial_f32\0",
            ),
            fn_qsa_compress_store: load_opt(&lib, b"sm75_qsa_compress_store_fp16\0"),
            fn_qsa_mqa_paged_decode: load_opt(&lib, b"sm75_qsa_mqa_paged_decode_fp16\0"),
            fn_qsa_expand_block_indices: load_opt(&lib, b"sm75_qsa_expand_block_indices\0"),
            fn_hc_down_inj_silu_gemv: load_opt(&lib, b"sm75_hc_down_inj_silu_gemv_fp16\0"),
            fn_hc_up_gate_mix_gemv: load_opt(&lib, b"sm75_hc_up_gate_mix_gemv_fp16\0"),
            fn_dcp_direct_gated_fp16: load_opt(
                &lib,
                b"sm75_dcp_direct_a2a_lse_reduce_gated_fp16\0",
            ),
            fn_qsa_topk_fast: load_opt(&lib, b"sm75_qsa_topk_fast\0"),
            fn_copy_strided_rows_fp16: load_opt(&lib, b"sm75_copy_strided_rows_fp16\0"),
            fn_vocab_row_lse_fp16: load_opt(&lib, b"sm75_vocab_row_lse_fp16\0"),
            fn_dflash2_dynamic_grouped_conv_scaled: load_opt(
                &lib,
                b"sm75_dflash2_dynamic_grouped_conv_scaled_fp16\0",
            ),
            fn_dflash2_residual_rmsnorm_bf16_f32: load_opt(
                &lib,
                b"sm75_dflash2_residual_rmsnorm_bf16_f32\0",
            ),
            fn_dflash2_swa_attn_scaled: load_opt(&lib, b"sm75_dflash2_swa_attn_scaled_fp16\0"),
            fn_dflash2_mlp_encode_bf16: load_opt(&lib, b"sm75_dflash2_mlp_encode_bf16_fp16\0"),
            fn_dflash2_mlp_sync_scales: load_opt(&lib, b"sm75_dflash2_mlp_sync_scales_fp16\0"),
            fn_dflash2_all_edges_partial: load_opt(&lib, b"sm75_dflash2_all_edges_partial_f32\0"),
            fn_p2p_dma_allgather_fp16: load_opt(&lib, b"sm75_p2p_dma_allgather_fp16\0"),
            fn_p2p_dma_reducescatter_fp16: load_opt(&lib, b"sm75_p2p_dma_reducescatter_fp16\0"),
            fn_humming_gemm_int8_group128,
            fn_humming_int8_kernel_count,
            fn_humming_register_int8_fallback,
            fn_int8_gemv_w8a8_group128: load_opt(&lib, b"sm75_int8_gemv_w8a8_group128\0"),
            fn_int8_gemv_w8a16_group128: load_opt(&lib, b"sm75_int8_gemv_w8a16_group128\0"),
            fn_quantize_dynamic_group128_fp16_to_int8: load_opt(
                &lib,
                b"sm75_quantize_dynamic_group128_fp16_to_int8\0",
            ),
            fn_rmsnorm_to_int8_g128: load_opt(&lib, b"sm75_rmsnorm_to_int8_g128\0"),
            fn_hc_mix_to_int8_g128: load_opt(&lib, b"sm75_hc_mix_to_int8_g128\0"),
            fn_silu_mul_to_int8_g128: load_opt(&lib, b"sm75_silu_mul_to_int8_g128\0"),
            fn_int8_repack_flat_weight: load_opt(&lib, b"sm75_int8_repack_flat_weight\0"),
            fn_hc_down_inj_gemv_w8a16: load_opt(&lib, b"sm75_hc_down_inj_gemv_w8a16\0"),
            fn_hc_up_gate_mix_gemv_w8a16: load_opt(&lib, b"sm75_hc_up_gate_mix_gemv_w8a16\0"),
            fn_hc_combine_norm_to_int8_g128: load_opt(&lib, b"sm75_hc_combine_norm_to_int8_g128\0"),
            fn_hc_silu_div_to_int8_g128: load_opt(&lib, b"sm75_hc_silu_div_to_int8_g128\0"),
            fn_fused_qknorm_rope_kv_store: load_opt(&lib, b"sm75_fused_qknorm_rope_kv_store\0"),
            fn_gdn_wy_prep_ap_fp16: load_opt(&lib, b"sm75_gdn_wy_prep_ap_fp16\0"),
            fn_gdn_wy_recurrent_o_fp16: load_opt(&lib, b"sm75_gdn_wy_recurrent_o_fp16\0"),
            fn_fa2_d256_paged_prefill_fp16: load_opt(&lib, b"sm75_fa2_d256_paged_prefill_fp16\0"),
            fn_nvfp4_repack_vec4: load_opt(&lib, b"sm75_nvfp4_repack_vec4\0"),
            fn_skinny_moe_nvfp4_w13_swiglu: load_opt(&lib, b"sm75_skinny_moe_nvfp4_w13_swiglu\0"),
            fn_skinny_moe_nvfp4_w2_shared_reduce: load_opt(
                &lib,
                b"sm75_skinny_moe_nvfp4_w2_shared_reduce\0",
            ),
            fn_transposed_tc_gemm_fp16_m2_8: load_opt(&lib, b"sm75_transposed_tc_gemm_fp16_m2_8\0"),
            fn_transposed_tc_gemm_int8_g128_m2_8: load_opt(
                &lib,
                b"sm75_transposed_tc_gemm_int8_g128_m2_8\0",
            ),
            fn_qsa_union_page_verify_m2_8: load_opt(&lib, b"sm75_qsa_union_page_verify_m2_8\0"),
            fn_qsa_scorer_hmma_m16n8k8: load_opt(&lib, b"sm75_qsa_scorer_hmma_m16n8k8\0"),
            fn_p2p_top1_reduce_fp16: load_opt(&lib, b"sm75_p2p_top1_reduce_fp16\0"),
            fn_p2p_spec_selector_graph: load_opt(&lib, b"sm75_p2p_spec_selector_graph\0"),
            fn_lm_head_int4_qpn4_certify_fp16: load_opt(
                &lib,
                b"sm75_lm_head_int4_qpn4_certify_fp16\0",
            ),
            fn_mtp_advance_draft_step: load_opt(&lib, b"sm75_mtp_advance_draft_step\0"),
            fn_mtp_sync_compact: load_opt(&lib, b"sm75_mtp_sync_compact\0"),
            fn_lm_head_hot_vocab_nvfp4: load_opt(&lib, b"sm75_lm_head_hot_vocab_nvfp4\0"),
            fn_skinny_moe_int8_g128_w8a16: load_opt(&lib, b"sm75_skinny_moe_int8_g128_w8a16\0"),
            fn_moe_scatter_add_weighted_compact_fp16: load_opt(
                &lib,
                b"sm75_moe_scatter_add_weighted_compact_fp16\0",
            ),
            fn_fa2_d256_paged_prefill_lse_fp16: load_opt(
                &lib,
                b"sm75_fa2_d256_paged_prefill_lse_fp16\0",
            ),
            fn_p2p_allreduce_fp32_hier: load_opt(&lib, b"sm75_p2p_allreduce_fp32_hier\0"),
            fn_p2p_allgather_fp16_hier: load_opt(&lib, b"sm75_p2p_allgather_fp16_hier\0"),
            fn_p2p_sm_uva_canary: load_opt(&lib, b"sm75_p2p_sm_uva_canary\0"),
            fn_quantize_per_row_i8_fp16: load_opt(&lib, b"sm75_quantize_per_row_i8_fp16\0"),
            fn_dequant_i32_per_row_col_to_fp16: load_opt(
                &lib,
                b"sm75_dequant_i32_per_row_col_to_fp16\0",
            ),
            fn_p2p_tp4_direct_rs_push4_fp16: load_opt(
                &lib,
                b"sm75_p2p_tp4_direct_rs_push4_fp16\0",
            ),
            fn_p2p_hier_pix_node_ar_fp16: load_opt(&lib, b"sm75_p2p_hier_pix_node_ar_fp16\0"),
            fn_p2p_ar_postnorm_res_prenorm_fp16: load_opt(
                &lib,
                b"sm75_p2p_ar_postnorm_res_prenorm_fp16\0",
            ),
            fn_qsa_indexer_causal_scores_fp16: load_opt(
                &lib,
                b"sm75_qsa_indexer_causal_scores_fp16\0",
            ),
            fn_fa2_d128_paged_prefill_fp16: load_opt(&lib, b"sm75_fa2_d128_paged_prefill_fp16\0"),
            fn_fa2_d128_decode_fp16: load_opt(&lib, b"sm75_fa2_d128_decode_fp16\0"),
            fn_nvfp4_embedding_lookup_fp16: load_opt(&lib, b"sm75_nvfp4_embedding_lookup_fp16\0"),
            fn_muse_qknorm_rope_kv_store_fp16: load_opt(
                &lib,
                b"sm75_muse_qknorm_rope_kv_store_fp16\0",
            ),
            fn_muse_sigmoid_gate_mul_strided_fp16: load_opt(
                &lib,
                b"sm75_muse_sigmoid_gate_mul_strided_fp16\0",
            ),
            fn_muse_postnorm_res_prenorm_fp16: load_opt(
                &lib,
                b"sm75_muse_postnorm_res_prenorm_fp16\0",
            ),
            fn_softcap_logits_fp32: load_opt(&lib, b"sm75_softcap_logits_fp32\0"),
            fn_qsa_plan_direct_bq4_dcp2: load_opt(&lib, b"sm75_qsa_plan_direct_bq4_dcp2\0"),
            fn_qsa_flash_bq4_g8_bn32_ptx: load_opt(&lib, b"sm75_qsa_flash_bq4_g8_bn32_ptx\0"),
            fn_qsa_indexer_causal_smem_fp16out: load_opt(
                &lib,
                b"sm75_qsa_indexer_causal_smem_fp16out\0",
            ),
            fn_qsa_topk512_2pass_sorted: load_opt(&lib, b"sm75_qsa_topk512_2pass_sorted\0"),
            fn_dcp2_a2a_lse_reduce_fp16_gated: load_opt(
                &lib,
                b"sm75_dcp2_a2a_lse_reduce_fp16_gated\0",
            ),
            fn_gdn_conv1d_split_l2norm_fp16: load_opt(
                &lib,
                b"sm75_gdn_conv1d_split_l2norm_fp16\0",
            ),
            fn_hc_stage1_norm_int8_inj_sm75: load_opt(
                &lib,
                b"sm75_hc_stage1_norm_int8_inj_sm75\0",
            ),
            fn_hc_stage2_up_imma_gate_mix_sm75: load_opt(
                &lib,
                b"sm75_hc_stage2_up_imma_gate_mix_sm75\0",
            ),
            fn_moe_prefill_fused_sm75: load_opt(&lib, b"sm75_moe_prefill_fused_sm75\0"),
            fn_p2p_push_reducescatter4_fp16: load_opt(
                &lib,
                b"sm75_p2p_push_reducescatter4_fp16\0",
            ),
            fn_p2p_push_allgather4_fp16: load_opt(&lib, b"sm75_p2p_push_allgather4_fp16\0"),
            fn_dflash_sum_peer_fp16: load_opt(&lib, b"sm75_dflash_sum_peer_fp16\0"),
            fn_moe_prefill_fused_int8_g128_sm75: load_opt(
                &lib,
                b"sm75_moe_prefill_fused_int8_g128_sm75\0",
            ),
            fn_gdn_wy_prep_ap_2cta_sm75: load_opt(&lib, b"sm75_gdn_wy_prep_ap_2cta_sm75\0"),
            fn_gdn_wy_recurrent_o_2cta_sm75: load_opt(
                &lib,
                b"sm75_gdn_wy_recurrent_o_2cta_sm75\0",
            ),
            fn_dense_prefill_int8_g128_fp16out_sm75: load_opt(
                &lib,
                b"sm75_dense_prefill_int8_g128_fp16out_sm75\0",
            ),
            fn_p2p_pair_reduce_fp16: load_opt(&lib, b"sm75_p2p_pair_reduce_fp16\0"),
            fn_p2p_pair_copy_fp16: load_opt(&lib, b"sm75_p2p_pair_copy_fp16\0"),
            fn_dcp2_pair_p2p_lse_fp16_gated: load_opt(
                &lib,
                b"sm75_dcp2_pair_p2p_lse_fp16_gated\0",
            ),
            fn_qsa_plan_bq2_union_blocks: load_opt(&lib, b"sm75_qsa_plan_bq2_union_blocks\0"),
            fn_qsa_flash_bq2_g8_bn32_ptx: load_opt(&lib, b"sm75_qsa_flash_bq2_g8_bn32_ptx\0"),
            fn_moe_nvfp4_gateup_bm64_fp32_2cta: load_opt(
                &lib,
                b"sm75_moe_nvfp4_gateup_bm64_fp32_2cta\0",
            ),
            fn_moe_nvfp4_prefill_2cta_fp32_sm75: load_opt(
                &lib,
                b"sm75_moe_nvfp4_prefill_2cta_fp32_sm75\0",
            ),
            fn_hc_stage1_combine_norm_inj_fp16: load_opt(
                &lib,
                b"sm75_hc_stage1_combine_norm_inj_fp16\0",
            ),
            fn_hc_stage2a_down_hmma_fp16: load_opt(
                &lib,
                b"sm75_hc_stage2a_down_hmma_fp16\0",
            ),
            fn_hc_stage2_up_hmma_gate_mix_fp16: load_opt(
                &lib,
                b"sm75_hc_stage2_up_hmma_gate_mix_fp16\0",
            ),
            fn_qsa_indexer_rev32k_workspace_bytes: load_opt(
                &lib,
                b"sm75_qsa_indexer_rev32k_workspace_bytes\0",
            ),
            fn_qsa_indexer_rev32k_topk512_fp16: load_opt(
                &lib,
                b"sm75_qsa_indexer_rev32k_topk512_fp16\0",
            ),
            fn_topk_softmax_strided_fp16: load_opt(
                &lib,
                b"sm75_topk_softmax_strided_fp16\0",
            ),
            fn_silu_and_mul_gated_fp16: load_opt(
                &lib,
                b"sm75_silu_and_mul_gated_fp16\0",
            ),
            fn_silu_mul_gated_to_int8_g128: load_opt(
                &lib,
                b"sm75_silu_mul_gated_to_int8_g128\0",
            ),
            fn_gdn_conv1d_split_l2norm_strided_fp16: load_opt(
                &lib,
                b"sm75_gdn_conv1d_split_l2norm_strided_fp16\0",
            ),
            fn_gdn_rmsnorm_sigmoid_gate_strided_fp16: load_opt(
                &lib,
                b"sm75_gdn_rmsnorm_sigmoid_gate_strided_fp16\0",
            ),
            fn_gdn_fused_sigmoid_gating_strided_fp16: load_opt(
                &lib,
                b"sm75_gdn_fused_sigmoid_gating_strided_fp16\0",
            ),
            fn_moe_nvfp4_prefill_2cta_fp32_gateup_sm75: load_opt(
                &lib,
                b"sm75_moe_nvfp4_prefill_2cta_fp32_gateup_sm75\0",
            ),
            fn_moe_nvfp4_prefill_2cta_fp32_down_sm75: load_opt(
                &lib,
                b"sm75_moe_nvfp4_prefill_2cta_fp32_down_sm75\0",
            ),
            fn_moe_prefill_fused_gateup_sm75: load_opt(
                &lib,
                b"sm75_moe_prefill_fused_gateup_sm75\0",
            ),
            fn_moe_prefill_fused_down_sm75: load_opt(
                &lib,
                b"sm75_moe_prefill_fused_down_sm75\0",
            ),
            fn_moe_prefill_fused_int8_g128_gateup_sm75: load_opt(
                &lib,
                b"sm75_moe_prefill_fused_int8_g128_gateup_sm75\0",
            ),
            fn_moe_prefill_fused_int8_g128_down_sm75: load_opt(
                &lib,
                b"sm75_moe_prefill_fused_int8_g128_down_sm75\0",
            ),
            fn_qsa_flash_bq4_g8_bn32_headsplit_ptx: load_opt(
                &lib,
                b"sm75_qsa_flash_bq4_g8_bn32_headsplit_ptx\0",
            ),
            fn_qsa_flash_bq2_g8_bn32_headsplit_ptx: load_opt(
                &lib,
                b"sm75_qsa_flash_bq2_g8_bn32_headsplit_ptx\0",
            ),
            fn_ar_quant_fp16_to_int8_g128: load_opt(&lib, b"sm75_ar_quant_fp16_to_int8_g128\0"),
            fn_ar_dequant_int8_g128_to_fp16: load_opt(
                &lib,
                b"sm75_ar_dequant_int8_g128_to_fp16\0",
            ),
            fn_p2p_pair_reduce_int8_g128_to_int8_g128: load_opt(
                &lib,
                b"sm75_p2p_pair_reduce_int8_g128_to_int8_g128\0",
            ),
            fn_p2p_pair_reduce_int8_g128_to_fp16: load_opt(
                &lib,
                b"sm75_p2p_pair_reduce_int8_g128_to_fp16\0",
            ),
            fn_p2p_push_reducescatter4_int8_g128: load_opt(
                &lib,
                b"sm75_p2p_push_reducescatter4_int8_g128\0",
            ),
            fn_p2p_push_allgather4_int8_g128: load_opt(
                &lib,
                b"sm75_p2p_push_allgather4_int8_g128\0",
            ),
            fn_qsa_compress_store_int8_soa: load_opt(&lib, b"sm75_qsa_compress_store_int8_soa\0"),
            fn_qsa_scorer_dp4a_int8_soa: load_opt(&lib, b"sm75_qsa_scorer_dp4a_int8_soa\0"),
            fn_qsa_dequant_pool2_int8_soa_to_fp16: load_opt(
                &lib,
                b"sm75_qsa_dequant_pool2_int8_soa_to_fp16\0",
            ),
            fn_qsa_indexer_rev32k_int8_soa_sm75: load_opt(
                &lib,
                b"sm75_qsa_indexer_rev32k_int8_soa_sm75\0",
            ),
            fn_hc_stage2a_down_imma_silu_sm75: load_opt(
                &lib,
                b"sm75_hc_stage2a_down_imma_silu_sm75\0",
            ),
            _humming_lib: humming_lib.map(std::mem::ManuallyDrop::new),
            _lib: std::mem::ManuallyDrop::new(lib),
        })
    }

    /// Strict load: fails if ANY C-ABI v1 symbol from `sm75_aot.h` is absent.
    pub fn load_strict(path: impl AsRef<Path>) -> Result<Self> {
        let lib = Self::load_from_path(path)?;
        let missing = lib.missing_symbols();
        if !missing.is_empty() {
            return Err(Sm75Error::Loader(format!(
                "libvllm_sm75_aot.so ({}) is missing {} required symbols: {}",
                lib.loaded_path.display(),
                missing.len(),
                missing.join(", ")
            )));
        }
        Ok(lib)
    }

    pub fn loaded_path(&self) -> &Path {
        &self.loaded_path
    }

    pub fn humming_lib_path(&self) -> Option<&Path> {
        self.humming_lib_path.as_deref()
    }

    pub fn abi_version(&self) -> i32 {
        self.abi_version
    }

    /// Return the list of optional C-ABI v1 kernel symbols not exported by this `.so`.
    pub fn missing_symbols(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        macro_rules! check_sym {
            ($field:ident, $name:literal) => {
                if self.$field.is_none() {
                    out.push($name);
                }
            };
        }
        check_sym!(fn_topk_softmax, "sm75_topk_softmax_token_alpha");
        check_sym!(fn_dcp_direct, "sm75_dcp_direct_a2a_lse_reduce");
        check_sym!(fn_qsa_paged, "sm75_qsa_paged_wmma");
        check_sym!(fn_qsa_merge_splitk, "sm75_qsa_merge_splitk");
        check_sym!(fn_gdn_pack_qk, "sm75_gdn_pack_qk_fp16");
        check_sym!(fn_gdn_forward, "sm75_gdn_forward_fp16");
        check_sym!(fn_gdn_wu, "gdn_wu_fp16");
        check_sym!(fn_gdn_h, "gdn_h_fp16");
        check_sym!(fn_gdn_o, "gdn_o_fp16");
        check_sym!(fn_humming_gemm, "sm75_humming_gemm");
        check_sym!(fn_humming_repack, "sm75_humming_repack_weight");
        check_sym!(fn_humming_kernel_count, "sm75_humming_registered_kernel_count");
        check_sym!(fn_flash_attn, "sm75_flash_attn_forward");
        check_sym!(fn_hc_expand, "sm75_hc_expand_streams_fp16");
        check_sym!(fn_hc_pre_mix, "sm75_hc_pre_mix_fp16");
        check_sym!(fn_hc_post_mix, "sm75_hc_post_mix_fp16");
        check_sym!(fn_hc_collapse, "sm75_hc_collapse_streams_fp16");
        check_sym!(fn_hc_dynamic_gates, "sm75_hc_dynamic_gates_fp16");
        check_sym!(fn_ple_engram_gate_fuse, "sm75_ple_engram_gate_fuse_fp16");
        check_sym!(fn_ple_dilated_conv1d, "sm75_ple_dilated_conv1d_fp16");
        check_sym!(fn_qsa_kv_quant_store, "sm75_qsa_kv_quant_store");
        check_sym!(fn_qsa_mqa_indexer, "sm75_qsa_mqa_indexer_fp16");
        check_sym!(fn_qsa_persistent_topk, "sm75_qsa_persistent_topk");
        check_sym!(fn_gdn_causal_conv1d, "sm75_gdn_causal_conv1d_fp16");
        check_sym!(fn_gdn_fused_sigmoid_gating, "sm75_gdn_fused_sigmoid_gating");
        check_sym!(fn_gdn_state_rollback, "sm75_gdn_state_rollback");
        check_sym!(fn_dflash2_grouped_conv, "sm75_dflash2_grouped_conv_fp16");
        check_sym!(fn_p2p_allreduce, "sm75_p2p_allreduce_fp16_residual_rmsnorm");
        check_sym!(fn_rmsnorm, "sm75_rmsnorm_fp16");
        check_sym!(fn_fused_add_rmsnorm, "sm75_fused_add_rmsnorm_fp16");
        check_sym!(fn_qk_rmsnorm, "sm75_qk_rmsnorm_fp16");
        check_sym!(fn_silu_and_mul, "sm75_silu_and_mul_fp16");
        check_sym!(fn_interleaved_mrope_3d, "sm75_interleaved_mrope_3d_fp16");
        check_sym!(fn_argmax, "sm75_argmax_fp16");
        check_sym!(fn_vit_pos_embed_bilinear, "sm75_vit_pos_embed_bilinear_fp16");
        check_sym!(fn_vit_rope_2d, "sm75_vit_rope_2d_fp16");
        check_sym!(fn_vit_deepstack_inject, "sm75_vit_deepstack_inject_fp16");
        check_sym!(fn_vit_layernorm, "sm75_vit_layernorm_fp16");
        check_sym!(fn_vit_bias_act, "sm75_vit_bias_act_fp16");
        check_sym!(fn_embedding_lookup_hc, "sm75_embedding_lookup_hc_fp16");
        check_sym!(fn_hc_combine_norm, "sm75_hc_combine_norm_fp16");
        check_sym!(fn_hc_silu_div, "sm75_hc_silu_div_fp16");
        check_sym!(fn_hc_gate_mix, "sm75_hc_gate_mix_fp16");
        check_sym!(fn_ple_gate, "sm75_ple_gate_fp16");
        check_sym!(fn_ple_dilated_conv_add, "sm75_ple_dilated_conv_add_fp16");
        check_sym!(fn_gdn_split_l2norm, "sm75_gdn_split_l2norm_fp16");
        check_sym!(fn_gdn_rmsnorm_silu_gate, "sm75_gdn_rmsnorm_silu_gate_fp16");
        check_sym!(fn_gdn_rmsnorm_sigmoid_gate, "sm75_gdn_rmsnorm_sigmoid_gate_fp16");
        check_sym!(fn_qsa_split_qgate, "sm75_qsa_split_qgate_fp16");
        check_sym!(fn_qsa_neox_partial_rope, "sm75_qsa_neox_partial_rope_fp16");
        check_sym!(fn_moe_align_ep_tokens, "sm75_moe_align_ep_tokens");
        check_sym!(fn_moe_scatter_add_shared, "sm75_moe_scatter_add_shared_fp16");
        check_sym!(fn_argmax_with_val, "sm75_argmax_with_val_fp16");
        check_sym!(fn_fp8_dequant_f16, "sm75_fp8_dequant_f16");
        check_sym!(fn_gdn_chunk_local_cumsum, "sm75_gdn_chunk_local_cumsum_fp32");
        check_sym!(fn_qsa_relu_sum_4heads, "sm75_qsa_relu_sum_4heads_fp16");
        check_sym!(fn_qsa_dequant_kv_range, "sm75_qsa_dequant_kv_range_fp16");
        check_sym!(
            fn_qsa_prefill_softmax_mask,
            "sm75_qsa_prefill_softmax_mask_fp16"
        );
        check_sym!(
            fn_qsa_online_softmax_update,
            "sm75_qsa_online_softmax_update_fp32"
        );
        check_sym!(
            fn_qsa_prefill_finalize_gate,
            "sm75_qsa_prefill_finalize_gate_fp16"
        );
        check_sym!(fn_moe_align_ep_compact, "sm75_moe_align_ep_compact");
        check_sym!(fn_moe_gather_compact, "sm75_moe_gather_compact_fp16");
        check_sym!(fn_silu_and_mul_compact, "sm75_silu_and_mul_compact_fp16");
        check_sym!(
            fn_moe_scatter_add_compact,
            "sm75_moe_scatter_add_compact_fp16"
        );
        check_sym!(fn_humming_select_block_m, "sm75_humming_select_block_m");
        check_sym!(fn_humming_gemm_bm, "sm75_humming_gemm_bm");
        check_sym!(fn_gdn_forward_indexed, "sm75_gdn_forward_indexed_fp16");
        check_sym!(
            fn_p2p_allreduce_hc_combine_norm,
            "sm75_p2p_allreduce_hc_combine_norm_fp16"
        );
        check_sym!(fn_p2p_allreduce_fp32, "sm75_p2p_allreduce_fp32");
        check_sym!(fn_p2p_allgather_fp16, "sm75_p2p_allgather_fp16");
        check_sym!(fn_fp16_gemv_nt, "sm75_fp16_gemv_nt");
        check_sym!(
            fn_vocab_parallel_embed_hc,
            "sm75_vocab_parallel_embed_hc_fp16"
        );
        check_sym!(fn_topk_vocab_fp16, "sm75_topk_vocab_fp16");
        check_sym!(
            fn_apply_rep_penalty_and_sample,
            "sm75_apply_rep_penalty_and_sample_fp16"
        );
        check_sym!(
            fn_qsa_dcp_localize_packed,
            "sm75_qsa_dcp_localize_packed_i32"
        );
        check_sym!(fn_qsa_dcp_gate_f32_to_f16, "sm75_qsa_dcp_gate_f32_to_f16");
        check_sym!(fn_gdn_spec_verify, "sm75_gdn_spec_verify_fp16");
        check_sym!(
            fn_gdn_causal_conv1d_spec,
            "sm75_gdn_causal_conv1d_spec_fp16"
        );
        check_sym!(fn_ple_dilated_conv_spec, "sm75_ple_dilated_conv_spec_fp16");
        check_sym!(
            fn_dflash2_dynamic_grouped_conv,
            "sm75_dflash2_dynamic_grouped_conv_fp16"
        );
        check_sym!(
            fn_dflash2_residual_rmsnorm_f32,
            "sm75_dflash2_residual_rmsnorm_f32"
        );
        check_sym!(fn_dflash2_kv_ring_store, "sm75_dflash2_kv_ring_store_fp16");
        check_sym!(fn_dflash2_swa_attn, "sm75_dflash2_swa_attn_fp16");
        check_sym!(
            fn_dflash2_candidate_edge_partial,
            "sm75_dflash2_candidate_edge_partial_f32"
        );
        check_sym!(fn_qsa_compress_store, "sm75_qsa_compress_store_fp16");
        check_sym!(fn_qsa_mqa_paged_decode, "sm75_qsa_mqa_paged_decode_fp16");
        check_sym!(fn_qsa_expand_block_indices, "sm75_qsa_expand_block_indices");
        check_sym!(fn_hc_down_inj_silu_gemv, "sm75_hc_down_inj_silu_gemv_fp16");
        check_sym!(fn_hc_up_gate_mix_gemv, "sm75_hc_up_gate_mix_gemv_fp16");
        check_sym!(
            fn_dcp_direct_gated_fp16,
            "sm75_dcp_direct_a2a_lse_reduce_gated_fp16"
        );
        check_sym!(fn_qsa_topk_fast, "sm75_qsa_topk_fast");
        check_sym!(fn_copy_strided_rows_fp16, "sm75_copy_strided_rows_fp16");
        check_sym!(fn_vocab_row_lse_fp16, "sm75_vocab_row_lse_fp16");
        check_sym!(
            fn_dflash2_dynamic_grouped_conv_scaled,
            "sm75_dflash2_dynamic_grouped_conv_scaled_fp16"
        );
        check_sym!(
            fn_dflash2_residual_rmsnorm_bf16_f32,
            "sm75_dflash2_residual_rmsnorm_bf16_f32"
        );
        check_sym!(
            fn_dflash2_swa_attn_scaled,
            "sm75_dflash2_swa_attn_scaled_fp16"
        );
        check_sym!(
            fn_dflash2_mlp_encode_bf16,
            "sm75_dflash2_mlp_encode_bf16_fp16"
        );
        check_sym!(
            fn_dflash2_mlp_sync_scales,
            "sm75_dflash2_mlp_sync_scales_fp16"
        );
        check_sym!(
            fn_dflash2_all_edges_partial,
            "sm75_dflash2_all_edges_partial_f32"
        );
        check_sym!(fn_p2p_dma_allgather_fp16, "sm75_p2p_dma_allgather_fp16");
        check_sym!(
            fn_p2p_dma_reducescatter_fp16,
            "sm75_p2p_dma_reducescatter_fp16"
        );
        check_sym!(
            fn_humming_gemm_int8_group128,
            "sm75_humming_gemm_int8_group128"
        );
        check_sym!(
            fn_humming_int8_kernel_count,
            "sm75_humming_int8_registered_kernel_count"
        );
        check_sym!(
            fn_humming_register_int8_fallback,
            "sm75_humming_register_int8_fallback_kernel"
        );
        check_sym!(fn_int8_gemv_w8a8_group128, "sm75_int8_gemv_w8a8_group128");
        check_sym!(fn_int8_gemv_w8a16_group128, "sm75_int8_gemv_w8a16_group128");
        check_sym!(
            fn_quantize_dynamic_group128_fp16_to_int8,
            "sm75_quantize_dynamic_group128_fp16_to_int8"
        );
        check_sym!(fn_rmsnorm_to_int8_g128, "sm75_rmsnorm_to_int8_g128");
        check_sym!(fn_hc_mix_to_int8_g128, "sm75_hc_mix_to_int8_g128");
        check_sym!(fn_silu_mul_to_int8_g128, "sm75_silu_mul_to_int8_g128");
        check_sym!(fn_int8_repack_flat_weight, "sm75_int8_repack_flat_weight");
        check_sym!(fn_hc_down_inj_gemv_w8a16, "sm75_hc_down_inj_gemv_w8a16");
        check_sym!(
            fn_hc_up_gate_mix_gemv_w8a16,
            "sm75_hc_up_gate_mix_gemv_w8a16"
        );
        check_sym!(
            fn_hc_combine_norm_to_int8_g128,
            "sm75_hc_combine_norm_to_int8_g128"
        );
        check_sym!(
            fn_hc_silu_div_to_int8_g128,
            "sm75_hc_silu_div_to_int8_g128"
        );
        check_sym!(
            fn_fused_qknorm_rope_kv_store,
            "sm75_fused_qknorm_rope_kv_store"
        );
        check_sym!(fn_gdn_wy_prep_ap_fp16, "sm75_gdn_wy_prep_ap_fp16");
        check_sym!(fn_gdn_wy_recurrent_o_fp16, "sm75_gdn_wy_recurrent_o_fp16");
        check_sym!(
            fn_fa2_d256_paged_prefill_fp16,
            "sm75_fa2_d256_paged_prefill_fp16"
        );
        check_sym!(fn_nvfp4_repack_vec4, "sm75_nvfp4_repack_vec4");
        check_sym!(
            fn_skinny_moe_nvfp4_w13_swiglu,
            "sm75_skinny_moe_nvfp4_w13_swiglu"
        );
        check_sym!(
            fn_skinny_moe_nvfp4_w2_shared_reduce,
            "sm75_skinny_moe_nvfp4_w2_shared_reduce"
        );
        check_sym!(
            fn_transposed_tc_gemm_fp16_m2_8,
            "sm75_transposed_tc_gemm_fp16_m2_8"
        );
        check_sym!(
            fn_transposed_tc_gemm_int8_g128_m2_8,
            "sm75_transposed_tc_gemm_int8_g128_m2_8"
        );
        check_sym!(
            fn_qsa_union_page_verify_m2_8,
            "sm75_qsa_union_page_verify_m2_8"
        );
        check_sym!(fn_qsa_scorer_hmma_m16n8k8, "sm75_qsa_scorer_hmma_m16n8k8");
        check_sym!(fn_p2p_top1_reduce_fp16, "sm75_p2p_top1_reduce_fp16");
        check_sym!(
            fn_p2p_spec_selector_graph,
            "sm75_p2p_spec_selector_graph"
        );
        check_sym!(
            fn_lm_head_int4_qpn4_certify_fp16,
            "sm75_lm_head_int4_qpn4_certify_fp16"
        );
        check_sym!(fn_mtp_advance_draft_step, "sm75_mtp_advance_draft_step");
        check_sym!(fn_mtp_sync_compact, "sm75_mtp_sync_compact");
        check_sym!(
            fn_lm_head_hot_vocab_nvfp4,
            "sm75_lm_head_hot_vocab_nvfp4"
        );
        check_sym!(
            fn_skinny_moe_int8_g128_w8a16,
            "sm75_skinny_moe_int8_g128_w8a16"
        );
        check_sym!(
            fn_moe_scatter_add_weighted_compact_fp16,
            "sm75_moe_scatter_add_weighted_compact_fp16"
        );
        check_sym!(
            fn_fa2_d256_paged_prefill_lse_fp16,
            "sm75_fa2_d256_paged_prefill_lse_fp16"
        );
        check_sym!(
            fn_p2p_allreduce_fp32_hier,
            "sm75_p2p_allreduce_fp32_hier"
        );
        check_sym!(
            fn_p2p_allgather_fp16_hier,
            "sm75_p2p_allgather_fp16_hier"
        );
        check_sym!(fn_p2p_sm_uva_canary, "sm75_p2p_sm_uva_canary");
        check_sym!(
            fn_quantize_per_row_i8_fp16,
            "sm75_quantize_per_row_i8_fp16"
        );
        check_sym!(
            fn_dequant_i32_per_row_col_to_fp16,
            "sm75_dequant_i32_per_row_col_to_fp16"
        );
        check_sym!(
            fn_p2p_tp4_direct_rs_push4_fp16,
            "sm75_p2p_tp4_direct_rs_push4_fp16"
        );
        check_sym!(
            fn_p2p_hier_pix_node_ar_fp16,
            "sm75_p2p_hier_pix_node_ar_fp16"
        );
        check_sym!(
            fn_p2p_ar_postnorm_res_prenorm_fp16,
            "sm75_p2p_ar_postnorm_res_prenorm_fp16"
        );
        check_sym!(
            fn_qsa_indexer_causal_scores_fp16,
            "sm75_qsa_indexer_causal_scores_fp16"
        );
        check_sym!(
            fn_fa2_d128_paged_prefill_fp16,
            "sm75_fa2_d128_paged_prefill_fp16"
        );
        check_sym!(fn_fa2_d128_decode_fp16, "sm75_fa2_d128_decode_fp16");
        check_sym!(
            fn_nvfp4_embedding_lookup_fp16,
            "sm75_nvfp4_embedding_lookup_fp16"
        );
        check_sym!(
            fn_muse_qknorm_rope_kv_store_fp16,
            "sm75_muse_qknorm_rope_kv_store_fp16"
        );
        check_sym!(
            fn_muse_sigmoid_gate_mul_strided_fp16,
            "sm75_muse_sigmoid_gate_mul_strided_fp16"
        );
        check_sym!(
            fn_muse_postnorm_res_prenorm_fp16,
            "sm75_muse_postnorm_res_prenorm_fp16"
        );
        check_sym!(fn_softcap_logits_fp32, "sm75_softcap_logits_fp32");
        check_sym!(fn_qsa_plan_direct_bq4_dcp2, "sm75_qsa_plan_direct_bq4_dcp2");
        check_sym!(
            fn_qsa_flash_bq4_g8_bn32_ptx,
            "sm75_qsa_flash_bq4_g8_bn32_ptx"
        );
        check_sym!(
            fn_qsa_indexer_causal_smem_fp16out,
            "sm75_qsa_indexer_causal_smem_fp16out"
        );
        check_sym!(fn_qsa_topk512_2pass_sorted, "sm75_qsa_topk512_2pass_sorted");
        check_sym!(
            fn_dcp2_a2a_lse_reduce_fp16_gated,
            "sm75_dcp2_a2a_lse_reduce_fp16_gated"
        );
        check_sym!(
            fn_gdn_conv1d_split_l2norm_fp16,
            "sm75_gdn_conv1d_split_l2norm_fp16"
        );
        check_sym!(
            fn_hc_stage1_norm_int8_inj_sm75,
            "sm75_hc_stage1_norm_int8_inj_sm75"
        );
        check_sym!(
            fn_hc_stage2_up_imma_gate_mix_sm75,
            "sm75_hc_stage2_up_imma_gate_mix_sm75"
        );
        check_sym!(fn_moe_prefill_fused_sm75, "sm75_moe_prefill_fused_sm75");
        check_sym!(
            fn_p2p_push_reducescatter4_fp16,
            "sm75_p2p_push_reducescatter4_fp16"
        );
        check_sym!(fn_p2p_push_allgather4_fp16, "sm75_p2p_push_allgather4_fp16");
        check_sym!(fn_dflash_sum_peer_fp16, "sm75_dflash_sum_peer_fp16");
        check_sym!(
            fn_moe_prefill_fused_int8_g128_sm75,
            "sm75_moe_prefill_fused_int8_g128_sm75"
        );
        check_sym!(
            fn_gdn_wy_prep_ap_2cta_sm75,
            "sm75_gdn_wy_prep_ap_2cta_sm75"
        );
        check_sym!(
            fn_gdn_wy_recurrent_o_2cta_sm75,
            "sm75_gdn_wy_recurrent_o_2cta_sm75"
        );
        check_sym!(
            fn_dense_prefill_int8_g128_fp16out_sm75,
            "sm75_dense_prefill_int8_g128_fp16out_sm75"
        );
        check_sym!(fn_p2p_pair_reduce_fp16, "sm75_p2p_pair_reduce_fp16");
        check_sym!(fn_p2p_pair_copy_fp16, "sm75_p2p_pair_copy_fp16");
        check_sym!(
            fn_dcp2_pair_p2p_lse_fp16_gated,
            "sm75_dcp2_pair_p2p_lse_fp16_gated"
        );
        check_sym!(
            fn_qsa_plan_bq2_union_blocks,
            "sm75_qsa_plan_bq2_union_blocks"
        );
        check_sym!(
            fn_qsa_flash_bq2_g8_bn32_ptx,
            "sm75_qsa_flash_bq2_g8_bn32_ptx"
        );
        check_sym!(
            fn_moe_nvfp4_gateup_bm64_fp32_2cta,
            "sm75_moe_nvfp4_gateup_bm64_fp32_2cta"
        );
        check_sym!(
            fn_moe_nvfp4_prefill_2cta_fp32_sm75,
            "sm75_moe_nvfp4_prefill_2cta_fp32_sm75"
        );
        check_sym!(
            fn_hc_stage1_combine_norm_inj_fp16,
            "sm75_hc_stage1_combine_norm_inj_fp16"
        );
        check_sym!(
            fn_hc_stage2a_down_hmma_fp16,
            "sm75_hc_stage2a_down_hmma_fp16"
        );
        check_sym!(
            fn_hc_stage2_up_hmma_gate_mix_fp16,
            "sm75_hc_stage2_up_hmma_gate_mix_fp16"
        );
        check_sym!(
            fn_qsa_indexer_rev32k_workspace_bytes,
            "sm75_qsa_indexer_rev32k_workspace_bytes"
        );
        check_sym!(
            fn_qsa_indexer_rev32k_topk512_fp16,
            "sm75_qsa_indexer_rev32k_topk512_fp16"
        );
        check_sym!(
            fn_topk_softmax_strided_fp16,
            "sm75_topk_softmax_strided_fp16"
        );
        check_sym!(fn_silu_and_mul_gated_fp16, "sm75_silu_and_mul_gated_fp16");
        check_sym!(
            fn_silu_mul_gated_to_int8_g128,
            "sm75_silu_mul_gated_to_int8_g128"
        );
        check_sym!(
            fn_gdn_conv1d_split_l2norm_strided_fp16,
            "sm75_gdn_conv1d_split_l2norm_strided_fp16"
        );
        check_sym!(
            fn_gdn_rmsnorm_sigmoid_gate_strided_fp16,
            "sm75_gdn_rmsnorm_sigmoid_gate_strided_fp16"
        );
        check_sym!(
            fn_gdn_fused_sigmoid_gating_strided_fp16,
            "sm75_gdn_fused_sigmoid_gating_strided_fp16"
        );
        check_sym!(
            fn_moe_nvfp4_prefill_2cta_fp32_gateup_sm75,
            "sm75_moe_nvfp4_prefill_2cta_fp32_gateup_sm75"
        );
        check_sym!(
            fn_moe_nvfp4_prefill_2cta_fp32_down_sm75,
            "sm75_moe_nvfp4_prefill_2cta_fp32_down_sm75"
        );
        check_sym!(
            fn_moe_prefill_fused_gateup_sm75,
            "sm75_moe_prefill_fused_gateup_sm75"
        );
        check_sym!(
            fn_moe_prefill_fused_down_sm75,
            "sm75_moe_prefill_fused_down_sm75"
        );
        check_sym!(
            fn_moe_prefill_fused_int8_g128_gateup_sm75,
            "sm75_moe_prefill_fused_int8_g128_gateup_sm75"
        );
        check_sym!(
            fn_moe_prefill_fused_int8_g128_down_sm75,
            "sm75_moe_prefill_fused_int8_g128_down_sm75"
        );
        check_sym!(
            fn_qsa_flash_bq4_g8_bn32_headsplit_ptx,
            "sm75_qsa_flash_bq4_g8_bn32_headsplit_ptx"
        );
        check_sym!(
            fn_qsa_flash_bq2_g8_bn32_headsplit_ptx,
            "sm75_qsa_flash_bq2_g8_bn32_headsplit_ptx"
        );
        check_sym!(
            fn_ar_quant_fp16_to_int8_g128,
            "sm75_ar_quant_fp16_to_int8_g128"
        );
        check_sym!(
            fn_ar_dequant_int8_g128_to_fp16,
            "sm75_ar_dequant_int8_g128_to_fp16"
        );
        check_sym!(
            fn_p2p_pair_reduce_int8_g128_to_int8_g128,
            "sm75_p2p_pair_reduce_int8_g128_to_int8_g128"
        );
        check_sym!(
            fn_p2p_pair_reduce_int8_g128_to_fp16,
            "sm75_p2p_pair_reduce_int8_g128_to_fp16"
        );
        check_sym!(
            fn_p2p_push_reducescatter4_int8_g128,
            "sm75_p2p_push_reducescatter4_int8_g128"
        );
        check_sym!(
            fn_p2p_push_allgather4_int8_g128,
            "sm75_p2p_push_allgather4_int8_g128"
        );
        check_sym!(
            fn_qsa_compress_store_int8_soa,
            "sm75_qsa_compress_store_int8_soa"
        );
        check_sym!(
            fn_qsa_scorer_dp4a_int8_soa,
            "sm75_qsa_scorer_dp4a_int8_soa"
        );
        check_sym!(
            fn_qsa_dequant_pool2_int8_soa_to_fp16,
            "sm75_qsa_dequant_pool2_int8_soa_to_fp16"
        );
        check_sym!(
            fn_qsa_indexer_rev32k_int8_soa_sm75,
            "sm75_qsa_indexer_rev32k_int8_soa_sm75"
        );
        check_sym!(
            fn_hc_stage2a_down_imma_silu_sm75,
            "sm75_hc_stage2a_down_imma_silu_sm75"
        );
        out
    }

    /* ===================================================================== */
    /* 0. ABI Handshake & Device Verification                                */
    /* ===================================================================== */

    pub fn sm75_aot_verify_device(&self, device_id: i32) -> Result<()> {
        let status = unsafe { (self.fn_verify_device)(device_id) };
        check_status(status, "sm75_aot_verify_device")
    }

    /* ===================================================================== */
    /* 1. Fused SM75 Warp-Level MoE Top-K Softmax + token_alpha              */
    /* ===================================================================== */

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid for the active CUDA context.
    pub unsafe fn topk_softmax_token_alpha(
        &self,
        args: &Sm75TopkSoftmaxArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_topk_softmax.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_topk_softmax_token_alpha",
        })?;
        check_status(f(args, stream), "sm75_topk_softmax_token_alpha")
    }

    /* ===================================================================== */
    /* 2. Direct UVA/IPC Symmetric-Memory DCP2/4 FP32 LSE All-to-All Reduce  */
    /* ===================================================================== */

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid for the active CUDA context.
    pub unsafe fn dcp_direct_a2a_lse_reduce(
        &self,
        args: &Sm75DirectDcpArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_dcp_direct.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_dcp_direct_a2a_lse_reduce",
        })?;
        check_status(f(args, stream), "sm75_dcp_direct_a2a_lse_reduce")
    }

    /* ===================================================================== */
    /* 3. SM75 WMMA QSA Sparse Paged Attention + Split-K Merge               */
    /* ===================================================================== */

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid for the active CUDA context.
    pub unsafe fn qsa_paged_wmma(
        &self,
        args: &Sm75QsaPagedArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_paged.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_paged_wmma",
        })?;
        check_status(f(args, stream), "sm75_qsa_paged_wmma")
    }

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid for the active CUDA context.
    pub unsafe fn qsa_merge_splitk(
        &self,
        args: &Sm75QsaMergeSplitkArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_merge_splitk.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_merge_splitk",
        })?;
        check_status(f(args, stream), "sm75_qsa_merge_splitk")
    }

    /* ===================================================================== */
    /* 4. GDN Legacy Recurrent Forward + Lane-Pack                           */
    /* ===================================================================== */

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid for the active CUDA context.
    pub unsafe fn gdn_pack_qk_fp16(
        &self,
        args: &Sm75GdnPackQkArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_pack_qk.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_gdn_pack_qk_fp16",
        })?;
        check_status(f(args, stream), "sm75_gdn_pack_qk_fp16")
    }

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid for the active CUDA context.
    pub unsafe fn gdn_forward_fp16(
        &self,
        args: &Sm75GdnForwardArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_forward.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_gdn_forward_fp16",
        })?;
        check_status(f(args, stream), "sm75_gdn_forward_fp16")
    }

    /* ===================================================================== */
    /* 5. GDN Tensor-Core Chunked Prefill                                    */
    /* ===================================================================== */

    /// # Safety
    /// All tensor pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_wu_fp16(
        &self,
        k: *const c_void,
        v: *const c_void,
        beta: *const c_void,
        g: *const c_void,
        w: *mut c_void,
        u: *mut c_void,
        cu_seqlens: *const c_void,
        chunk_indices: *const c_void,
        nt_total: c_int,
        t: c_int,
        h: c_int,
        hg: c_int,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_wu.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "gdn_wu_fp16",
        })?;
        check_status(
            f(
                k,
                v,
                beta,
                g,
                w,
                u,
                cu_seqlens,
                chunk_indices,
                nt_total,
                t,
                h,
                hg,
                stream,
            ),
            "gdn_wu_fp16",
        )
    }

    /// # Safety
    /// All tensor pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_h_fp16(
        &self,
        k: *const c_void,
        w: *const c_void,
        u: *const c_void,
        g: *const c_void,
        h0: *const c_void,
        h: *mut c_void,
        v_new: *mut c_void,
        ht: *mut c_void,
        cu_seqlens: *const c_void,
        chunk_offsets: *const c_void,
        ckpt_state: *mut c_void,
        ckpt_offsets: *const c_void,
        ckpt_is_fp16: c_int,
        n: c_int,
        t: c_int,
        h_dim: c_int,
        hg: c_int,
        v_dim: c_int,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_h.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "gdn_h_fp16",
        })?;
        check_status(
            f(
                k,
                w,
                u,
                g,
                h0,
                h,
                v_new,
                ht,
                cu_seqlens,
                chunk_offsets,
                ckpt_state,
                ckpt_offsets,
                ckpt_is_fp16,
                n,
                t,
                h_dim,
                hg,
                v_dim,
                stream,
            ),
            "gdn_h_fp16",
        )
    }

    /// # Safety
    /// All tensor pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_o_fp16(
        &self,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        h: *const c_void,
        g: *const c_void,
        o: *mut c_void,
        cu_seqlens: *const c_void,
        chunk_indices: *const c_void,
        scale: f32,
        nt_total: c_int,
        t: c_int,
        h_dim: c_int,
        hg: c_int,
        v_dim: c_int,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_o.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "gdn_o_fp16",
        })?;
        check_status(
            f(
                q,
                k,
                v,
                h,
                g,
                o,
                cu_seqlens,
                chunk_indices,
                scale,
                nt_total,
                t,
                h_dim,
                hg,
                v_dim,
                stream,
            ),
            "gdn_o_fp16",
        )
    }

    /* ===================================================================== */
    /* 6. Humming SM75 Offline AOT GEMM & GPU Weight Repack                  */
    /* ===================================================================== */

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid.
    pub unsafe fn humming_gemm(
        &self,
        args: &Sm75HummingGemmArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_humming_gemm.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_humming_gemm",
        })?;
        check_status(f(args, stream), "sm75_humming_gemm")
    }

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid.
    pub unsafe fn humming_repack_weight(
        &self,
        args: &Sm75HummingRepackArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_humming_repack.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_humming_repack_weight",
        })?;
        check_status(f(args, stream), "sm75_humming_repack_weight")
    }

    pub fn humming_registered_kernel_count(&self) -> Result<i32> {
        let f = self.fn_humming_kernel_count.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_humming_registered_kernel_count",
        })?;
        Ok(unsafe { f() })
    }

    /* ===================================================================== */
    /* 7. FlashInfer / SM75 AOT Attention                                    */
    /* ===================================================================== */

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid.
    pub unsafe fn flash_attn_forward(
        &self,
        args: &Sm75FlashAttnArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_flash_attn.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_flash_attn_forward",
        })?;
        check_status(f(args, stream), "sm75_flash_attn_forward")
    }

    /* ===================================================================== */
    /* 8a. HyperConnection (HC_COUNT=4, HC_LOWRANK=256)                      */
    /* ===================================================================== */

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    pub unsafe fn hc_expand_streams_fp16(
        &self,
        hidden_in: *const c_void,
        streams_out: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        hc_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_expand.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_expand_streams_fp16",
        })?;
        check_status(
            f(hidden_in, streams_out, num_tokens, hidden_size, hc_count, stream),
            "sm75_hc_expand_streams_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_pre_mix_fp16(
        &self,
        streams_in: *const c_void,
        alpha_pre: *const f32,
        beta_pre: *const f32,
        branch_out: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        hc_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_pre_mix.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_pre_mix_fp16",
        })?;
        check_status(
            f(
                streams_in,
                alpha_pre,
                beta_pre,
                branch_out,
                num_tokens,
                hidden_size,
                hc_count,
                stream,
            ),
            "sm75_hc_pre_mix_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_post_mix_fp16(
        &self,
        streams_in: *const c_void,
        branch_in: *const c_void,
        h_res: *const f32,
        beta_post: *const f32,
        streams_out: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        hc_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_post_mix.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_post_mix_fp16",
        })?;
        check_status(
            f(
                streams_in,
                branch_in,
                h_res,
                beta_post,
                streams_out,
                num_tokens,
                hidden_size,
                hc_count,
                stream,
            ),
            "sm75_hc_post_mix_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_collapse_streams_fp16(
        &self,
        streams_in: *const c_void,
        weights: *const f32,
        hidden_out: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        hc_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_collapse.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_collapse_streams_fp16",
        })?;
        check_status(
            f(
                streams_in,
                weights,
                hidden_out,
                num_tokens,
                hidden_size,
                hc_count,
                stream,
            ),
            "sm75_hc_collapse_streams_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_dynamic_gates_fp16(
        &self,
        normed_streams: *const c_void,
        phi_pre: *const c_void,
        phi_post: *const c_void,
        phi_res: *const c_void,
        bias_pre: *const f32,
        bias_post: *const f32,
        bias_res: *const f32,
        alpha_scale: f32,
        out_pre: *mut f32,
        out_post: *mut f32,
        out_res: *mut f32,
        num_tokens: i64,
        hc_count: i32,
        lowrank: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_dynamic_gates.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_dynamic_gates_fp16",
        })?;
        check_status(
            f(
                normed_streams,
                phi_pre,
                phi_post,
                phi_res,
                bias_pre,
                bias_post,
                bias_res,
                alpha_scale,
                out_pre,
                out_post,
                out_res,
                num_tokens,
                hc_count,
                lowrank,
                stream,
            ),
            "sm75_hc_dynamic_gates_fp16",
        )
    }

    /* ===================================================================== */
    /* 8b. PLE / Engram                                                      */
    /* ===================================================================== */

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_engram_gate_fuse_fp16(
        &self,
        hidden: *const c_void,
        engram_embed: *const c_void,
        w_k: *const c_void,
        w_v: *const c_void,
        rms_h_weight: *const c_void,
        rms_e_weight: *const c_void,
        out_hidden: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_ple_engram_gate_fuse.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_ple_engram_gate_fuse_fp16",
        })?;
        check_status(
            f(
                hidden,
                engram_embed,
                w_k,
                w_v,
                rms_h_weight,
                rms_e_weight,
                out_hidden,
                num_tokens,
                hidden_size,
                eps,
                stream,
            ),
            "sm75_ple_engram_gate_fuse_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_dilated_conv1d_fp16(
        &self,
        x_in: *const c_void,
        conv_weight: *const c_void,
        conv_state: *mut c_void,
        state_indices: *const i32,
        y_out: *mut c_void,
        num_tokens: i32,
        channels: i32,
        kernel_size: i32,
        dilation: i32,
        is_prefill: i32,
        cu_seqlens: *const i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_ple_dilated_conv1d.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_ple_dilated_conv1d_fp16",
        })?;
        check_status(
            f(
                x_in,
                conv_weight,
                conv_state,
                state_indices,
                y_out,
                num_tokens,
                channels,
                kernel_size,
                dilation,
                is_prefill,
                cu_seqlens,
                stream,
            ),
            "sm75_ple_dilated_conv1d_fp16",
        )
    }

    /* ===================================================================== */
    /* 8c. QSA Pipeline                                                      */
    /* ===================================================================== */

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_kv_quant_store(
        &self,
        k_in: *const c_void,
        v_in: *const c_void,
        slot_mapping: *const i64,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        num_tokens: i32,
        kv_heads: i32,
        head_dim: i32,
        page_size: i32,
        kv_format: i32,
        k_scale: f32,
        v_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_kv_quant_store.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_kv_quant_store",
        })?;
        check_status(
            f(
                k_in,
                v_in,
                slot_mapping,
                k_cache,
                v_cache,
                num_tokens,
                kv_heads,
                head_dim,
                page_size,
                kv_format,
                k_scale,
                v_scale,
                stream,
            ),
            "sm75_qsa_kv_quant_store",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_mqa_indexer_fp16(
        &self,
        q_idx: *const c_void,
        k_idx_cache: *const c_void,
        block_table: *const i32,
        token_to_req: *const i32,
        seq_lens: *const i32,
        scores_out: *mut f32,
        num_tokens: i32,
        idx_heads: i32,
        idx_dim: i32,
        page_size: i32,
        max_blocks_per_seq: i32,
        max_seq_len: i32,
        scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_mqa_indexer.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_mqa_indexer_fp16",
        })?;
        check_status(
            f(
                q_idx,
                k_idx_cache,
                block_table,
                token_to_req,
                seq_lens,
                scores_out,
                num_tokens,
                idx_heads,
                idx_dim,
                page_size,
                max_blocks_per_seq,
                max_seq_len,
                scale,
                stream,
            ),
            "sm75_qsa_mqa_indexer_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_persistent_topk(
        &self,
        scores_in: *const f32,
        seq_lens: *const i32,
        indices_out: *mut i32,
        num_tokens: i32,
        max_seq_len: i32,
        top_k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_persistent_topk.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_persistent_topk",
        })?;
        check_status(
            f(
                scores_in,
                seq_lens,
                indices_out,
                num_tokens,
                max_seq_len,
                top_k,
                stream,
            ),
            "sm75_qsa_persistent_topk",
        )
    }

    /* ===================================================================== */
    /* 8d. GDN Speculative Ops & DFlash2 Conv                                */
    /* ===================================================================== */

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_causal_conv1d_fp16(
        &self,
        x_in: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        conv_state: *mut c_void,
        state_indices: *const i32,
        y_out: *mut c_void,
        num_tokens: i32,
        channels: i32,
        kernel_size: i32,
        silu_activation: i32,
        is_prefill: i32,
        cu_seqlens: *const i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_causal_conv1d.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_gdn_causal_conv1d_fp16",
        })?;
        check_status(
            f(
                x_in,
                weight,
                bias,
                conv_state,
                state_indices,
                y_out,
                num_tokens,
                channels,
                kernel_size,
                silu_activation,
                is_prefill,
                cu_seqlens,
                stream,
            ),
            "sm75_gdn_causal_conv1d_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_fused_sigmoid_gating(
        &self,
        a_in: *const c_void,
        b_in: *const c_void,
        a_log: *const f32,
        dt_bias: *const f32,
        g_out: *mut f32,
        beta_out: *mut f32,
        num_tokens: i64,
        v_heads: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_fused_sigmoid_gating
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_fused_sigmoid_gating",
            })?;
        check_status(
            f(
                a_in, b_in, a_log, dt_bias, g_out, beta_out, num_tokens, v_heads, stream,
            ),
            "sm75_gdn_fused_sigmoid_gating",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_state_rollback(
        &self,
        src_conv_state: *const c_void,
        dst_conv_state: *mut c_void,
        src_ssm_state: *const f32,
        dst_ssm_state: *mut f32,
        src_slots: *const i32,
        dst_slots: *const i32,
        num_seqs: i32,
        conv_elems_per_slot: i32,
        ssm_elems_per_slot: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_state_rollback.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_gdn_state_rollback",
        })?;
        check_status(
            f(
                src_conv_state,
                dst_conv_state,
                src_ssm_state,
                dst_ssm_state,
                src_slots,
                dst_slots,
                num_seqs,
                conv_elems_per_slot,
                ssm_elems_per_slot,
                stream,
            ),
            "sm75_gdn_state_rollback",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_grouped_conv_fp16(
        &self,
        x_in: *const c_void,
        weight: *const c_void,
        y_out: *mut c_void,
        batch_size: i32,
        block_size: i32,
        hidden_size: i32,
        kernel_size: i32,
        group_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_dflash2_grouped_conv.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_dflash2_grouped_conv_fp16",
        })?;
        check_status(
            f(
                x_in,
                weight,
                y_out,
                batch_size,
                block_size,
                hidden_size,
                kernel_size,
                group_size,
                stream,
            ),
            "sm75_dflash2_grouped_conv_fp16",
        )
    }

    /* ===================================================================== */
    /* 8e. Direct UVA P2P Collectives                                        */
    /* ===================================================================== */

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid.
    pub unsafe fn p2p_allreduce_fp16_residual_rmsnorm(
        &self,
        args: &Sm75P2pAllReduceArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_p2p_allreduce.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_p2p_allreduce_fp16_residual_rmsnorm",
        })?;
        check_status(f(args, stream), "sm75_p2p_allreduce_fp16_residual_rmsnorm")
    }

    /* ===================================================================== */
    /* 8f. Common Elementwise, RoPE 3D Interleaved, Sampler                  */
    /* ===================================================================== */

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rmsnorm_fp16(
        &self,
        x: *const c_void,
        weight: *const c_void,
        out: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        eps: f32,
        add_unit_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_rmsnorm.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_rmsnorm_fp16",
        })?;
        check_status(
            f(
                x,
                weight,
                out,
                num_tokens,
                hidden_size,
                eps,
                add_unit_offset,
                stream,
            ),
            "sm75_rmsnorm_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fused_add_rmsnorm_fp16(
        &self,
        x_inout: *mut c_void,
        residual_inout: *mut c_void,
        weight: *const c_void,
        num_tokens: i64,
        hidden_size: i32,
        eps: f32,
        add_unit_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_fused_add_rmsnorm.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_fused_add_rmsnorm_fp16",
        })?;
        check_status(
            f(
                x_inout,
                residual_inout,
                weight,
                num_tokens,
                hidden_size,
                eps,
                add_unit_offset,
                stream,
            ),
            "sm75_fused_add_rmsnorm_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qk_rmsnorm_fp16(
        &self,
        qk_inout: *mut c_void,
        weight: *const c_void,
        num_tokens: i64,
        num_heads: i32,
        head_dim: i32,
        eps: f32,
        add_unit_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qk_rmsnorm.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qk_rmsnorm_fp16",
        })?;
        check_status(
            f(
                qk_inout,
                weight,
                num_tokens,
                num_heads,
                head_dim,
                eps,
                add_unit_offset,
                stream,
            ),
            "sm75_qk_rmsnorm_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    pub unsafe fn silu_and_mul_fp16(
        &self,
        gate_up: *const c_void,
        out: *mut c_void,
        num_tokens: i64,
        inter_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_silu_and_mul.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_silu_and_mul_fp16",
        })?;
        check_status(
            f(gate_up, out, num_tokens, inter_size, stream),
            "sm75_silu_and_mul_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn interleaved_mrope_3d_fp16(
        &self,
        q_inout: *mut c_void,
        k_inout: *mut c_void,
        pos_ids_3d: *const i32,
        cos_sin_cache: *const f32,
        num_tokens: i64,
        num_q_heads: i32,
        num_k_heads: i32,
        head_dim: i32,
        rotary_dim: i32,
        mrope_sec_t: i32,
        mrope_sec_h: i32,
        mrope_sec_w: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_interleaved_mrope_3d.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_interleaved_mrope_3d_fp16",
        })?;
        check_status(
            f(
                q_inout,
                k_inout,
                pos_ids_3d,
                cos_sin_cache,
                num_tokens,
                num_q_heads,
                num_k_heads,
                head_dim,
                rotary_dim,
                mrope_sec_t,
                mrope_sec_h,
                mrope_sec_w,
                stream,
            ),
            "sm75_interleaved_mrope_3d_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    pub unsafe fn argmax_fp16(
        &self,
        logits: *const c_void,
        out_ids: *mut i32,
        batch_size: i32,
        vocab_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_argmax.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_argmax_fp16",
        })?;
        check_status(
            f(logits, out_ids, batch_size, vocab_size, stream),
            "sm75_argmax_fp16",
        )
    }

    /* ===================================================================== */
    /* 9. Vision ViT Helper Kernels                                          */
    /* ===================================================================== */

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vit_pos_embed_bilinear_fp16(
        &self,
        patch_in: *const c_void,
        pos_table: *const c_void,
        grid_thw: *const i32,
        out: *mut c_void,
        num_images: i32,
        total_patches: i32,
        hidden_size: i32,
        table_grid_h: i32,
        table_grid_w: i32,
        spatial_merge_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_vit_pos_embed_bilinear
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_vit_pos_embed_bilinear_fp16",
            })?;
        check_status(
            f(
                patch_in,
                pos_table,
                grid_thw,
                out,
                num_images,
                total_patches,
                hidden_size,
                table_grid_h,
                table_grid_w,
                spatial_merge_size,
                stream,
            ),
            "sm75_vit_pos_embed_bilinear_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vit_rope_2d_fp16(
        &self,
        q_inout: *mut c_void,
        k_inout: *mut c_void,
        cos_sin_2d: *const f32,
        total_patches: i32,
        num_heads: i32,
        head_dim: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_vit_rope_2d.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_vit_rope_2d_fp16",
        })?;
        check_status(
            f(
                q_inout,
                k_inout,
                cos_sin_2d,
                total_patches,
                num_heads,
                head_dim,
                stream,
            ),
            "sm75_vit_rope_2d_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    pub unsafe fn vit_deepstack_inject_fp16(
        &self,
        hidden_inout: *mut c_void,
        visual_embeds: *const c_void,
        visual_token_indices: *const i32,
        num_visual_tokens: i32,
        hidden_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_vit_deepstack_inject.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_vit_deepstack_inject_fp16",
        })?;
        check_status(
            f(
                hidden_inout,
                visual_embeds,
                visual_token_indices,
                num_visual_tokens,
                hidden_size,
                stream,
            ),
            "sm75_vit_deepstack_inject_fp16",
        )
    }

    /// # Safety
    /// All non-null pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vit_layernorm_fp16(
        &self,
        x: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        out: *mut c_void,
        num_rows: i64,
        hidden_size: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_vit_layernorm.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_vit_layernorm_fp16",
        })?;
        check_status(
            f(x, weight, bias, out, num_rows, hidden_size, eps, stream),
            "sm75_vit_layernorm_fp16",
        )
    }

    /// # Safety
    /// All non-null pointers and `stream` must be valid device pointers.
    pub unsafe fn vit_bias_act_fp16(
        &self,
        x_inout: *mut c_void,
        bias: *const c_void,
        num_rows: i64,
        cols: i32,
        act_mode: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_vit_bias_act.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_vit_bias_act_fp16",
        })?;
        check_status(
            f(x_inout, bias, num_rows, cols, act_mode, stream),
            "sm75_vit_bias_act_fp16",
        )
    }

    /* ===================================================================== */
    /* 10. Phase 4: Full 40L Qwen4-35B-A3B / 64L Qwen3.8 Real-Weight Glue    */
    /* ===================================================================== */

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn embedding_lookup_hc_fp16(
        &self,
        embed_table: *const c_void,
        token_ids: *const i32,
        out_hc_streams: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        hc_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_embedding_lookup_hc
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_embedding_lookup_hc_fp16",
            })?;
        check_status(
            f(
                embed_table,
                token_ids,
                out_hc_streams,
                num_tokens,
                hidden_size,
                hc_count,
                stream,
            ),
            "sm75_embedding_lookup_hc_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_combine_norm_fp16(
        &self,
        residual: *const c_void,
        block_out: *const c_void,
        inj_logits: *const c_void,
        norm_w: *const c_void,
        out_res: *mut c_void,
        out_xn: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        hc_count: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_combine_norm.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_combine_norm_fp16",
        })?;
        check_status(
            f(
                residual,
                block_out,
                inj_logits,
                norm_w,
                out_res,
                out_xn,
                num_tokens,
                hidden_size,
                hc_count,
                eps,
                stream,
            ),
            "sm75_hc_combine_norm_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    pub unsafe fn hc_silu_div_fp16(
        &self,
        x_in: *const c_void,
        y_out: *mut c_void,
        num_tokens: i64,
        dim: i32,
        hc_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_silu_div.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_silu_div_fp16",
        })?;
        check_status(
            f(x_in, y_out, num_tokens, dim, hc_count, stream),
            "sm75_hc_silu_div_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_gate_mix_fp16(
        &self,
        xn: *const c_void,
        gate: *const c_void,
        block_out: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        hc_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_gate_mix.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_gate_mix_fp16",
        })?;
        check_status(
            f(xn, gate, block_out, num_tokens, hidden_size, hc_count, stream),
            "sm75_hc_gate_mix_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_gate_fp16(
        &self,
        key: *const c_void,
        value: *const c_void,
        hidden: *const c_void,
        norm_key_w: *const c_void,
        norm_query_w: *const c_void,
        norm_conv_w: *const c_void,
        gated_out: *mut c_void,
        conv_in_out: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        hc_count: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_ple_gate.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_ple_gate_fp16",
        })?;
        check_status(
            f(
                key,
                value,
                hidden,
                norm_key_w,
                norm_query_w,
                norm_conv_w,
                gated_out,
                conv_in_out,
                num_tokens,
                hidden_size,
                hc_count,
                eps,
                stream,
            ),
            "sm75_ple_gate_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_dilated_conv_add_fp16(
        &self,
        conv_in: *const c_void,
        conv_w: *const c_void,
        conv_state: *mut c_void,
        gated_in: *const c_void,
        hidden_inout: *mut c_void,
        state_indices: *const i32,
        cu_seqlens: *const i32,
        num_tokens: i32,
        num_seqs: i32,
        channels: i32,
        kernel_size: i32,
        dilation: i32,
        is_prefill: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_ple_dilated_conv_add
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_ple_dilated_conv_add_fp16",
            })?;
        check_status(
            f(
                conv_in,
                conv_w,
                conv_state,
                gated_in,
                hidden_inout,
                state_indices,
                cu_seqlens,
                num_tokens,
                num_seqs,
                channels,
                kernel_size,
                dilation,
                is_prefill,
                stream,
            ),
            "sm75_ple_dilated_conv_add_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_split_l2norm_fp16(
        &self,
        conv_qkv: *const c_void,
        q_out: *mut c_void,
        k_out: *mut c_void,
        v_out: *mut c_void,
        num_tokens: i64,
        q_heads: i32,
        v_heads: i32,
        head_dim: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_split_l2norm.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_gdn_split_l2norm_fp16",
        })?;
        check_status(
            f(
                conv_qkv,
                q_out,
                k_out,
                v_out,
                num_tokens,
                q_heads,
                v_heads,
                head_dim,
                eps,
                stream,
            ),
            "sm75_gdn_split_l2norm_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_rmsnorm_silu_gate_fp16(
        &self,
        o_in: *const c_void,
        z_in: *const c_void,
        norm_w: *const c_void,
        out: *mut c_void,
        num_tokens: i64,
        v_heads: i32,
        head_dim: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_rmsnorm_silu_gate
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_rmsnorm_silu_gate_fp16",
            })?;
        check_status(
            f(
                o_in, z_in, norm_w, out, num_tokens, v_heads, head_dim, eps, stream,
            ),
            "sm75_gdn_rmsnorm_silu_gate_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_rmsnorm_sigmoid_gate_fp16(
        &self,
        o_in: *const c_void,
        z_in: *const c_void,
        norm_w: *const c_void,
        out: *mut c_void,
        num_tokens: i64,
        v_heads: i32,
        head_dim: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_rmsnorm_sigmoid_gate
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_rmsnorm_sigmoid_gate_fp16",
            })?;
        check_status(
            f(
                o_in, z_in, norm_w, out, num_tokens, v_heads, head_dim, eps, stream,
            ),
            "sm75_gdn_rmsnorm_sigmoid_gate_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_split_qgate_fp16(
        &self,
        q_gate_in: *const c_void,
        q_out: *mut c_void,
        gate_out: *mut c_void,
        num_tokens: i64,
        num_heads: i32,
        head_dim: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_split_qgate.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_split_qgate_fp16",
        })?;
        check_status(
            f(
                q_gate_in, q_out, gate_out, num_tokens, num_heads, head_dim, stream,
            ),
            "sm75_qsa_split_qgate_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_neox_partial_rope_fp16(
        &self,
        q_inout: *mut c_void,
        k_inout: *mut c_void,
        positions: *const i32,
        num_tokens: i64,
        num_q_heads: i32,
        num_k_heads: i32,
        head_dim: i32,
        rotary_dim: i32,
        rope_theta: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_neox_partial_rope
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_neox_partial_rope_fp16",
            })?;
        check_status(
            f(
                q_inout,
                k_inout,
                positions,
                num_tokens,
                num_q_heads,
                num_k_heads,
                head_dim,
                rotary_dim,
                rope_theta,
                stream,
            ),
            "sm75_qsa_neox_partial_rope_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_align_ep_tokens(
        &self,
        topk_ids: *const i32,
        sorted_ids: *mut u32,
        expert_ids: *mut u32,
        num_tokens_padded: *mut u32,
        num_tokens: i32,
        top_k: i32,
        expert_start: i32,
        num_local_experts: i32,
        block_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_align_ep_tokens
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_align_ep_tokens",
            })?;
        check_status(
            f(
                topk_ids,
                sorted_ids,
                expert_ids,
                num_tokens_padded,
                num_tokens,
                top_k,
                expert_start,
                num_local_experts,
                block_size,
                stream,
            ),
            "sm75_moe_align_ep_tokens",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_scatter_add_shared_fp16(
        &self,
        moe_w2_out: *const c_void,
        topk_ids: *const i32,
        shared_out: *const c_void,
        shared_gate_logit: *const c_void,
        out_hidden: *mut c_void,
        num_tokens: i64,
        top_k: i32,
        hidden_size: i32,
        expert_start: i32,
        num_local_experts: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_scatter_add_shared
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_scatter_add_shared_fp16",
            })?;
        check_status(
            f(
                moe_w2_out,
                topk_ids,
                shared_out,
                shared_gate_logit,
                out_hidden,
                num_tokens,
                top_k,
                hidden_size,
                expert_start,
                num_local_experts,
                stream,
            ),
            "sm75_moe_scatter_add_shared_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn argmax_with_val_fp16(
        &self,
        logits: *const c_void,
        out_ids: *mut i32,
        out_vals: *mut f32,
        batch_size: i32,
        vocab_size: i32,
        vocab_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_argmax_with_val.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_argmax_with_val_fp16",
        })?;
        check_status(
            f(
                logits,
                out_ids,
                out_vals,
                batch_size,
                vocab_size,
                vocab_offset,
                stream,
            ),
            "sm75_argmax_with_val_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fp8_dequant_f16(
        &self,
        src_fp8: *const u8,
        scale_inv: *const c_void,
        scale_is_bf16: i32,
        dst_f16: *mut c_void,
        rows: i32,
        cols: i32,
        block_r: i32,
        block_c: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_fp8_dequant_f16.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_fp8_dequant_f16",
        })?;
        check_status(
            f(
                src_fp8,
                scale_inv,
                scale_is_bf16,
                dst_f16,
                rows,
                cols,
                block_r,
                block_c,
                stream,
            ),
            "sm75_fp8_dequant_f16",
        )
    }

    /* ===================================================================== */
    /* 11. Waves 1-3: Prefill, Decode Fusion, DCP2/4, Spec & DFlash2-7       */
    /* ===================================================================== */

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_chunk_local_cumsum_fp32(
        &self,
        g_in: *const f32,
        g_cumsum: *mut f32,
        cu_seqlens: *const i32,
        chunk_indices: *mut i32,
        chunk_offsets: *mut i32,
        total_tokens: i32,
        num_seqs: i32,
        num_v_heads: i32,
        nt_total: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_chunk_local_cumsum
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_chunk_local_cumsum_fp32",
            })?;
        check_status(
            f(
                g_in,
                g_cumsum,
                cu_seqlens,
                chunk_indices,
                chunk_offsets,
                total_tokens,
                num_seqs,
                num_v_heads,
                nt_total,
                stream,
            ),
            "sm75_gdn_chunk_local_cumsum_fp32",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_relu_sum_4heads_fp16(
        &self,
        raw_scores: *const c_void,
        vis_lens: *const i32,
        out_scores: *mut f32,
        num_rows: i32,
        kv_len: i32,
        kv_offset: i32,
        total_kv_stride: i32,
        scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_relu_sum_4heads.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_relu_sum_4heads_fp16",
        })?;
        check_status(
            f(
                raw_scores,
                vis_lens,
                out_scores,
                num_rows,
                kv_len,
                kv_offset,
                total_kv_stride,
                scale,
                stream,
            ),
            "sm75_qsa_relu_sum_4heads_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_dequant_kv_range_fp16(
        &self,
        k_cache: *const c_void,
        v_cache: *const c_void,
        block_table_row: *const i32,
        token_indices: *const i32,
        lut: *const c_void,
        k_out: *mut c_void,
        v_out: *mut c_void,
        kv_start: i32,
        kv_tile: i32,
        num_blocks: i32,
        page_size: i32,
        table_width: i32,
        kv_heads: i32,
        kv_head_idx: i32,
        head_dim: i32,
        kv_format: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_dequant_kv_range.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_dequant_kv_range_fp16",
        })?;
        check_status(
            f(
                k_cache,
                v_cache,
                block_table_row,
                token_indices,
                lut,
                k_out,
                v_out,
                kv_start,
                kv_tile,
                num_blocks,
                page_size,
                table_width,
                kv_heads,
                kv_head_idx,
                head_dim,
                kv_format,
                stream,
            ),
            "sm75_qsa_dequant_kv_range_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_prefill_softmax_mask_fp16(
        &self,
        scores_in: *const c_void,
        q_positions: *const i32,
        kv_positions: *const i32,
        row_max: *mut f32,
        row_sum: *mut f32,
        p_out_f16: *mut c_void,
        o_acc_f32: *mut f32,
        q_tile: i32,
        num_heads: i32,
        kv_tile: i32,
        head_dim: i32,
        q_start_pos: i32,
        kv_start_pos: i32,
        causal: i32,
        is_first_tile: i32,
        scores_is_fp32: i32,
        softmax_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_prefill_softmax_mask
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_prefill_softmax_mask_fp16",
            })?;
        check_status(
            f(
                scores_in,
                q_positions,
                kv_positions,
                row_max,
                row_sum,
                p_out_f16,
                o_acc_f32,
                q_tile,
                num_heads,
                kv_tile,
                head_dim,
                q_start_pos,
                kv_start_pos,
                causal,
                is_first_tile,
                scores_is_fp32,
                softmax_scale,
                stream,
            ),
            "sm75_qsa_prefill_softmax_mask_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_online_softmax_update_fp32(
        &self,
        scores_f32: *const f32,
        q_positions: *const i32,
        kv_positions: *const i32,
        row_max: *mut f32,
        row_sum: *mut f32,
        p_out_f16: *mut c_void,
        o_acc_f32: *mut f32,
        q_tile: i32,
        num_heads: i32,
        kv_tile: i32,
        head_dim: i32,
        q_start_pos: i32,
        kv_start_pos: i32,
        causal: i32,
        is_first_tile: i32,
        softmax_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_online_softmax_update
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_online_softmax_update_fp32",
            })?;
        check_status(
            f(
                scores_f32,
                q_positions,
                kv_positions,
                row_max,
                row_sum,
                p_out_f16,
                o_acc_f32,
                q_tile,
                num_heads,
                kv_tile,
                head_dim,
                q_start_pos,
                kv_start_pos,
                causal,
                is_first_tile,
                softmax_scale,
                stream,
            ),
            "sm75_qsa_online_softmax_update_fp32",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_prefill_finalize_gate_fp16(
        &self,
        o_acc_f32: *const f32,
        row_max: *const f32,
        row_sum: *const f32,
        output_gate: *const c_void,
        output: *mut c_void,
        out_lse: *mut f32,
        num_rows: i32,
        head_dim: i32,
        output_scale: f32,
        return_lse: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_prefill_finalize_gate
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_prefill_finalize_gate_fp16",
            })?;
        check_status(
            f(
                o_acc_f32,
                row_max,
                row_sum,
                output_gate,
                output,
                out_lse,
                num_rows,
                head_dim,
                output_scale,
                return_lse,
                stream,
            ),
            "sm75_qsa_prefill_finalize_gate_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_align_ep_compact(
        &self,
        topk_ids: *const i32,
        topk_weights: *const f32,
        sorted_ids: *mut u32,
        expert_ids: *mut u32,
        num_tokens_padded: *mut u32,
        num_local_routes: *mut u32,
        token_compact_slots: *mut i32,
        compact_src_tokens: *mut i32,
        compact_weights: *mut f32,
        workspace: *mut u32,
        num_tokens: i32,
        top_k: i32,
        expert_start: i32,
        num_local_experts: i32,
        block_size: i32,
        compact_cap: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_moe_align_ep_compact.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_moe_align_ep_compact",
        })?;
        check_status(
            f(
                topk_ids,
                topk_weights,
                sorted_ids,
                expert_ids,
                num_tokens_padded,
                num_local_routes,
                token_compact_slots,
                compact_src_tokens,
                compact_weights,
                workspace,
                num_tokens,
                top_k,
                expert_start,
                num_local_experts,
                block_size,
                compact_cap,
                stream,
            ),
            "sm75_moe_align_ep_compact",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_gather_compact_fp16(
        &self,
        x_in: *const c_void,
        compact_src_tokens: *const i32,
        num_local_routes: *const u32,
        a_compact_out: *mut c_void,
        compact_cap: i32,
        hidden_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_moe_gather_compact.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_moe_gather_compact_fp16",
        })?;
        check_status(
            f(
                x_in,
                compact_src_tokens,
                num_local_routes,
                a_compact_out,
                compact_cap,
                hidden_size,
                stream,
            ),
            "sm75_moe_gather_compact_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn silu_and_mul_compact_fp16(
        &self,
        gate_up: *const c_void,
        out: *mut c_void,
        num_local_routes: *const u32,
        compact_cap: i32,
        inter_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_silu_and_mul_compact.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_silu_and_mul_compact_fp16",
        })?;
        check_status(
            f(
                gate_up,
                out,
                num_local_routes,
                compact_cap,
                inter_size,
                stream,
            ),
            "sm75_silu_and_mul_compact_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_scatter_add_compact_fp16(
        &self,
        moe_w2_compact: *const c_void,
        token_compact_slots: *const i32,
        shared_out: *const c_void,
        shared_gate_logit: *const c_void,
        out_hidden: *mut c_void,
        num_tokens: i64,
        top_k: i32,
        hidden_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_scatter_add_compact
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_scatter_add_compact_fp16",
            })?;
        check_status(
            f(
                moe_w2_compact,
                token_compact_slots,
                shared_out,
                shared_gate_logit,
                out_hidden,
                num_tokens,
                top_k,
                hidden_size,
                stream,
            ),
            "sm75_moe_scatter_add_compact_fp16",
        )
    }

    /// Query the registered Humming AOT `block_m` tile (`16`, `64`, or `0` if unsupported)
    /// for a shape + M-bucket so `moe_align` and `humming_gemm_bm` always agree.
    #[allow(clippy::too_many_arguments)]
    pub fn humming_select_block_m(
        &self,
        gemm_kind: i32,
        weight_dtype: i32,
        num_experts: u32,
        shape_m: u32,
        shape_n: u32,
        shape_k: u32,
        use_routed_scale: i32,
        use_stream_k: i32,
    ) -> Result<u32> {
        let f = self
            .fn_humming_select_block_m
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_humming_select_block_m",
            })?;
        Ok(unsafe {
            f(
                gemm_kind,
                weight_dtype,
                num_experts,
                shape_m,
                shape_n,
                shape_k,
                use_routed_scale,
                use_stream_k,
            )
        })
    }

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid.
    pub unsafe fn humming_gemm_bm(
        &self,
        args: &Sm75HummingGemmArgs,
        preferred_block_m: u32,
        stream: Sm75Stream,
    ) -> Result<()> {
        if let Some(f) = self.fn_humming_gemm_bm {
            return check_status(f(args, preferred_block_m, stream), "sm75_humming_gemm_bm");
        }
        // Fallback for older companion libhumming_sm75_aot.so without sm75_humming_gemm_bm.
        if preferred_block_m == 0 || preferred_block_m == 16 {
            if let Some(f) = self.fn_humming_gemm {
                return check_status(f(args, stream), "sm75_humming_gemm");
            }
        }
        Err(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_humming_gemm_bm",
        })
    }

    /// # Safety
    /// Device pointers inside `args`, `state_indices` (if non-null), and `stream` must be valid.
    pub unsafe fn gdn_forward_indexed_fp16(
        &self,
        args: &Sm75GdnForwardArgs,
        state_indices: *const i32,
        max_seq_tokens: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_forward_indexed.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_gdn_forward_indexed_fp16",
        })?;
        check_status(
            f(args, state_indices, max_seq_tokens, stream),
            "sm75_gdn_forward_indexed_fp16",
        )
    }

    /// # Safety
    /// All pointers inside `p2p_args`, optional HC pointers, and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_allreduce_hc_combine_norm_fp16(
        &self,
        p2p_args: &Sm75P2pAllReduceArgs,
        residual: *const c_void,
        inj_logits: *const c_void,
        norm_w: *const c_void,
        out_res: *mut c_void,
        out_xn: *mut c_void,
        hc_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_allreduce_hc_combine_norm
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_allreduce_hc_combine_norm_fp16",
            })?;
        check_status(
            f(
                p2p_args,
                residual,
                inj_logits,
                norm_w,
                out_res,
                out_xn,
                hc_count,
                stream,
            ),
            "sm75_p2p_allreduce_hc_combine_norm_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_allreduce_fp32(
        &self,
        local_input: *const f32,
        output: *mut f32,
        peer_buf_ptrs: *const u64,
        peer_flag_ptrs: *const u64,
        local_staging: *mut f32,
        local_flags: *mut u32,
        epoch: *mut u64,
        elems: i64,
        world_size: i32,
        rank: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_p2p_allreduce_fp32.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_p2p_allreduce_fp32",
        })?;
        check_status(
            f(
                local_input,
                output,
                peer_buf_ptrs,
                peer_flag_ptrs,
                local_staging,
                local_flags,
                epoch,
                elems,
                world_size,
                rank,
                stream,
            ),
            "sm75_p2p_allreduce_fp32",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_allgather_fp16(
        &self,
        local_input: *const c_void,
        output: *mut c_void,
        peer_buf_ptrs: *const u64,
        peer_flag_ptrs: *const u64,
        local_staging: *mut c_void,
        local_flags: *mut u32,
        epoch: *mut u64,
        num_rows: i64,
        local_row_elems: i32,
        world_size: i32,
        rank: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_p2p_allgather_fp16.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_p2p_allgather_fp16",
        })?;
        check_status(
            f(
                local_input,
                output,
                peer_buf_ptrs,
                peer_flag_ptrs,
                local_staging,
                local_flags,
                epoch,
                num_rows,
                local_row_elems,
                world_size,
                rank,
                stream,
            ),
            "sm75_p2p_allgather_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fp16_gemv_nt(
        &self,
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_fp16_gemv_nt.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_fp16_gemv_nt",
        })?;
        check_status(f(a, b, c, m, n, k, stream), "sm75_fp16_gemv_nt")
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vocab_parallel_embed_hc_fp16(
        &self,
        embed_table: *const c_void,
        token_ids: *const i32,
        out_hc_streams: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        hc_count: i32,
        vocab_start: i32,
        vocab_end: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_vocab_parallel_embed_hc
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_vocab_parallel_embed_hc_fp16",
            })?;
        check_status(
            f(
                embed_table,
                token_ids,
                out_hc_streams,
                num_tokens,
                hidden_size,
                hc_count,
                vocab_start,
                vocab_end,
                stream,
            ),
            "sm75_vocab_parallel_embed_hc_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn topk_vocab_fp16(
        &self,
        logits: *const c_void,
        out_ids: *mut i32,
        out_vals: *mut f32,
        batch_size: i32,
        vocab_size: i32,
        vocab_offset: i32,
        top_k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_topk_vocab_fp16.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_topk_vocab_fp16",
        })?;
        check_status(
            f(
                logits,
                out_ids,
                out_vals,
                batch_size,
                vocab_size,
                vocab_offset,
                top_k,
                stream,
            ),
            "sm75_topk_vocab_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply_rep_penalty_and_sample_fp16(
        &self,
        logits_inout: *mut c_void,
        penalty_token_ids: *const i32,
        penalty_lens: *const i32,
        rep_penalties: *const f32,
        temperatures: *const f32,
        top_ks: *const i32,
        top_ps: *const f32,
        min_ps: *const f32,
        seeds: *const u64,
        out_token_ids: *mut i32,
        out_probs: *mut f32,
        out_topk_ids: *mut i32,
        out_topk_vals: *mut f32,
        batch_size: i32,
        vocab_size: i32,
        vocab_offset: i32,
        max_penalty_len: i32,
        extract_k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_apply_rep_penalty_and_sample
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_apply_rep_penalty_and_sample_fp16",
            })?;
        check_status(
            f(
                logits_inout,
                penalty_token_ids,
                penalty_lens,
                rep_penalties,
                temperatures,
                top_ks,
                top_ps,
                min_ps,
                seeds,
                out_token_ids,
                out_probs,
                out_topk_ids,
                out_topk_vals,
                batch_size,
                vocab_size,
                vocab_offset,
                max_penalty_len,
                extract_k,
                stream,
            ),
            "sm75_apply_rep_penalty_and_sample_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_dcp_localize_packed_i32(
        &self,
        src_indices: *const i32,
        dst_indices: *mut i32,
        dst_counts: *mut i32,
        stride_src_row: i64,
        stride_dst_row: i64,
        num_rows: i32,
        sel_width: i32,
        dcp_world_size: i32,
        dcp_rank: i32,
        interleave_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_dcp_localize_packed
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_dcp_localize_packed_i32",
            })?;
        check_status(
            f(
                src_indices,
                dst_indices,
                dst_counts,
                stride_src_row,
                stride_dst_row,
                num_rows,
                sel_width,
                dcp_world_size,
                dcp_rank,
                interleave_size,
                stream,
            ),
            "sm75_qsa_dcp_localize_packed_i32",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_dcp_gate_f32_to_f16(
        &self,
        merged_f32: *const f32,
        output_gate: *const c_void,
        out_f16: *mut c_void,
        total_elems: i64,
        gate_is_fp32: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_dcp_gate_f32_to_f16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_dcp_gate_f32_to_f16",
            })?;
        check_status(
            f(
                merged_f32,
                output_gate,
                out_f16,
                total_elems,
                gate_is_fp32,
                stream,
            ),
            "sm75_qsa_dcp_gate_f32_to_f16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_spec_verify_fp16(
        &self,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        gate: *const f32,
        beta: *const f32,
        ssm_state: *mut f32,
        output: *mut c_void,
        seq_state_indices: *const i32,
        prev_accepted_slots: *const i32,
        cu_seqlens: *const i32,
        num_seqs: i32,
        tokens_per_seq: i32,
        max_spec_slots: i32,
        q_heads: i32,
        v_heads: i32,
        scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_spec_verify.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_gdn_spec_verify_fp16",
        })?;
        check_status(
            f(
                q,
                k,
                v,
                gate,
                beta,
                ssm_state,
                output,
                seq_state_indices,
                prev_accepted_slots,
                cu_seqlens,
                num_seqs,
                tokens_per_seq,
                max_spec_slots,
                q_heads,
                v_heads,
                scale,
                stream,
            ),
            "sm75_gdn_spec_verify_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_causal_conv1d_spec_fp16(
        &self,
        x_in: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        conv_state: *mut c_void,
        state_indices: *const i32,
        prev_accepted_slots: *const i32,
        cu_seqlens: *const i32,
        y_out: *mut c_void,
        num_seqs: i32,
        tokens_per_seq: i32,
        channels: i32,
        kernel_size: i32,
        state_buf_len: i32,
        silu_activation: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_causal_conv1d_spec
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_causal_conv1d_spec_fp16",
            })?;
        check_status(
            f(
                x_in,
                weight,
                bias,
                conv_state,
                state_indices,
                prev_accepted_slots,
                cu_seqlens,
                y_out,
                num_seqs,
                tokens_per_seq,
                channels,
                kernel_size,
                state_buf_len,
                silu_activation,
                stream,
            ),
            "sm75_gdn_causal_conv1d_spec_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_dilated_conv_spec_fp16(
        &self,
        conv_in: *const c_void,
        conv_w: *const c_void,
        conv_state: *mut c_void,
        gated_in: *const c_void,
        hidden_inout: *mut c_void,
        state_indices: *const i32,
        prev_accepted_slots: *const i32,
        cu_seqlens: *const i32,
        num_seqs: i32,
        tokens_per_seq: i32,
        channels: i32,
        kernel_size: i32,
        dilation: i32,
        state_buf_len: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_ple_dilated_conv_spec
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_ple_dilated_conv_spec_fp16",
            })?;
        check_status(
            f(
                conv_in,
                conv_w,
                conv_state,
                gated_in,
                hidden_inout,
                state_indices,
                prev_accepted_slots,
                cu_seqlens,
                num_seqs,
                tokens_per_seq,
                channels,
                kernel_size,
                dilation,
                state_buf_len,
                stream,
            ),
            "sm75_ple_dilated_conv_spec_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_dynamic_grouped_conv_fp16(
        &self,
        x_in: *const c_void,
        base: *const c_void,
        delta: *const c_void,
        y_out: *mut c_void,
        num_rows: i32,
        block_size: i32,
        hidden_size: i32,
        taps: i32,
        group_size: i32,
        output_fp32: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dflash2_dynamic_grouped_conv
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dflash2_dynamic_grouped_conv_fp16",
            })?;
        check_status(
            f(
                x_in,
                base,
                delta,
                y_out,
                num_rows,
                block_size,
                hidden_size,
                taps,
                group_size,
                output_fp32,
                stream,
            ),
            "sm75_dflash2_dynamic_grouped_conv_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_residual_rmsnorm_f32(
        &self,
        x: *const c_void,
        residual_in: *const f32,
        weight: *const c_void,
        out_f16: *mut c_void,
        residual_out: *mut f32,
        num_rows: i64,
        hidden_size: i32,
        eps: f32,
        x_is_fp32: i32,
        x_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dflash2_residual_rmsnorm_f32
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dflash2_residual_rmsnorm_f32",
            })?;
        check_status(
            f(
                x,
                residual_in,
                weight,
                out_f16,
                residual_out,
                num_rows,
                hidden_size,
                eps,
                x_is_fp32,
                x_scale,
                stream,
            ),
            "sm75_dflash2_residual_rmsnorm_f32",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_kv_ring_store_fp16(
        &self,
        k_in: *const c_void,
        v_in: *const c_void,
        ring_slots: *const i32,
        k_ring: *mut c_void,
        v_ring: *mut c_void,
        num_tokens: i32,
        kv_heads: i32,
        head_dim: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_dflash2_kv_ring_store.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_dflash2_kv_ring_store_fp16",
        })?;
        check_status(
            f(
                k_in, v_in, ring_slots, k_ring, v_ring, num_tokens, kv_heads, head_dim, stream,
            ),
            "sm75_dflash2_kv_ring_store_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_swa_attn_fp16(
        &self,
        q_block: *const c_void,
        k_block: *const c_void,
        v_block: *const c_void,
        k_ring: *const c_void,
        v_ring: *const c_void,
        seq_slots: *const i32,
        ctx_lens: *const i32,
        sink_bias: *const f32,
        out_block: *mut c_void,
        batch_size: i32,
        block_size: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        window_size: i32,
        causal: i32,
        softmax_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_dflash2_swa_attn.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_dflash2_swa_attn_fp16",
        })?;
        check_status(
            f(
                q_block,
                k_block,
                v_block,
                k_ring,
                v_ring,
                seq_slots,
                ctx_lens,
                sink_bias,
                out_block,
                batch_size,
                block_size,
                q_heads,
                kv_heads,
                head_dim,
                window_size,
                causal,
                softmax_scale,
                stream,
            ),
            "sm75_dflash2_swa_attn_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_candidate_edge_partial_f32(
        &self,
        prev_token_ids: *const i32,
        cand_ids: *const i32,
        hidden_proj: *const c_void,
        pred_codebook: *const c_void,
        succ_codebook: *const c_void,
        out_partial: *mut f32,
        num_rows: i32,
        num_preds: i32,
        top_k: i32,
        rank_local: i32,
        vocab_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dflash2_candidate_edge_partial
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dflash2_candidate_edge_partial_f32",
            })?;
        check_status(
            f(
                prev_token_ids,
                cand_ids,
                hidden_proj,
                pred_codebook,
                succ_codebook,
                out_partial,
                num_rows,
                num_preds,
                top_k,
                rank_local,
                vocab_size,
                stream,
            ),
            "sm75_dflash2_candidate_edge_partial_f32",
        )
    }

    /* ===================================================================== */
    /* 11k. R1A-02/03: QSA Compress4 Store, Single-Kernel Paged Decode & Expand */
    /* ===================================================================== */

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_compress_store_fp16(
        &self,
        raw_k_in: *const c_void,
        positions: *const i64,
        rope_positions: *const i64,
        token_to_req: *const i32,
        raw_k_ring: *mut c_void,
        k_ln_weight: *const c_void,
        comp_block_table: *const i32,
        compressed_k_cache: *mut c_void,
        num_tokens: i32,
        idx_dim: i32,
        compress_ratio: i32,
        ring_cap: i32,
        page_size: i32,
        comp_table_width: i32,
        rotary_dim: i32,
        rope_theta: f32,
        rms_eps: f32,
        gemma_mode: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_compress_store.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_compress_store_fp16",
        })?;
        check_status(
            f(
                raw_k_in,
                positions,
                rope_positions,
                token_to_req,
                raw_k_ring,
                k_ln_weight,
                comp_block_table,
                compressed_k_cache,
                num_tokens,
                idx_dim,
                compress_ratio,
                ring_cap,
                page_size,
                comp_table_width,
                rotary_dim,
                rope_theta,
                rms_eps,
                gemma_mode,
                stream,
            ),
            "sm75_qsa_compress_store_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_mqa_paged_decode_fp16(
        &self,
        q_idx: *const c_void,
        compressed_k_cache: *const c_void,
        comp_block_table: *const i32,
        token_to_req: *const i32,
        visible_blocks: *const i32,
        scores_out: *mut f32,
        num_tokens: i32,
        num_reqs: i32,
        decode_query_len: i32,
        idx_heads: i32,
        idx_dim: i32,
        page_size: i32,
        comp_table_width: i32,
        max_comp_blocks: i32,
        scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_mqa_paged_decode.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_mqa_paged_decode_fp16",
        })?;
        check_status(
            f(
                q_idx,
                compressed_k_cache,
                comp_block_table,
                token_to_req,
                visible_blocks,
                scores_out,
                num_tokens,
                num_reqs,
                decode_query_len,
                idx_heads,
                idx_dim,
                page_size,
                comp_table_width,
                max_comp_blocks,
                scale,
                stream,
            ),
            "sm75_qsa_mqa_paged_decode_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_expand_block_indices(
        &self,
        block_indices: *const i32,
        query_positions: *const i64,
        visible_blocks: *const i32,
        out_indices: *mut i32,
        num_tokens: i32,
        block_topk: i32,
        block_indices_stride: i32,
        compress_ratio: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_expand_block_indices
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_expand_block_indices",
            })?;
        check_status(
            f(
                block_indices,
                query_positions,
                visible_blocks,
                out_indices,
                num_tokens,
                block_topk,
                block_indices_stride,
                compress_ratio,
                stream,
            ),
            "sm75_qsa_expand_block_indices",
        )
    }

    /* ===================================================================== */
    /* 11l. R1A-05: Fused Decode HC GEMV & Fused Gated Direct DCP            */
    /* ===================================================================== */

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_down_inj_silu_gemv_fp16(
        &self,
        x_norm: *const c_void,
        w_down_inj: *const c_void,
        out_down_act: *mut c_void,
        out_next_inj: *mut c_void,
        m: i32,
        lowrank: i32,
        hc_count: i32,
        k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_down_inj_silu_gemv.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_down_inj_silu_gemv_fp16",
        })?;
        check_status(
            f(
                x_norm,
                w_down_inj,
                out_down_act,
                out_next_inj,
                m,
                lowrank,
                hc_count,
                k,
                stream,
            ),
            "sm75_hc_down_inj_silu_gemv_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_up_gate_mix_gemv_fp16(
        &self,
        down_act: *const c_void,
        w_up: *const c_void,
        x_norm: *const c_void,
        out_block_in: *mut c_void,
        m: i32,
        hidden: i32,
        hc_count: i32,
        lowrank: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_up_gate_mix_gemv.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_up_gate_mix_gemv_fp16",
        })?;
        check_status(
            f(
                down_act,
                w_up,
                x_norm,
                out_block_in,
                m,
                hidden,
                hc_count,
                lowrank,
                stream,
            ),
            "sm75_hc_up_gate_mix_gemv_fp16",
        )
    }

    /// # Safety
    /// Device pointers inside `args`, `output_gate`, `out_fp16`, and `stream` must be valid.
    pub unsafe fn dcp_direct_a2a_lse_reduce_gated_fp16(
        &self,
        args: &Sm75DirectDcpArgs,
        output_gate: *const c_void,
        out_fp16: *mut c_void,
        gate_mode: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_dcp_direct_gated_fp16.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_dcp_direct_a2a_lse_reduce_gated_fp16",
        })?;
        check_status(
            f(args, output_gate, out_fp16, gate_mode, stream),
            "sm75_dcp_direct_a2a_lse_reduce_gated_fp16",
        )
    }

    /* ===================================================================== */
    /* 11m. R1-A.3: Fast Multi-CTA QSA Top-K, Strided Row Scatter & Vocab LSE */
    /* ===================================================================== */

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_topk_fast(
        &self,
        scores_in: *const f32,
        seq_lens: *const i32,
        indices_out: *mut i32,
        workspace: *mut c_void,
        workspace_bytes: i32,
        num_tokens: i32,
        max_seq_len: i32,
        top_k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_topk_fast.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_topk_fast",
        })?;
        check_status(
            f(
                scores_in,
                seq_lens,
                indices_out,
                workspace,
                workspace_bytes,
                num_tokens,
                max_seq_len,
                top_k,
                stream,
            ),
            "sm75_qsa_topk_fast",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn copy_strided_rows_fp16(
        &self,
        src: *const c_void,
        dst: *mut c_void,
        num_rows: i64,
        row_elems: i32,
        dst_stride_elems: i32,
        dst_col_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_copy_strided_rows_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_copy_strided_rows_fp16",
            })?;
        check_status(
            f(
                src,
                dst,
                num_rows,
                row_elems,
                dst_stride_elems,
                dst_col_offset,
                stream,
            ),
            "sm75_copy_strided_rows_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vocab_row_lse_fp16(
        &self,
        logits: *const c_void,
        out_max: *mut f32,
        out_sum_exp: *mut f32,
        num_rows: i32,
        vocab_local: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_vocab_row_lse_fp16.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_vocab_row_lse_fp16",
        })?;
        check_status(
            f(logits, out_max, out_sum_exp, num_rows, vocab_local, stream),
            "sm75_vocab_row_lse_fp16",
        )
    }

    /* ===================================================================== */
    /* 11n. R1A-4B: DFlash2-7 SM75 BF16 Transport, Scaled SWA & All-Edges    */
    /* ===================================================================== */

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_dynamic_grouped_conv_scaled_fp16(
        &self,
        x_in: *const c_void,
        base: *const c_void,
        delta: *const c_void,
        x_row_scales: *const f32,
        y_out: *mut c_void,
        num_rows: i32,
        block_size: i32,
        hidden_size: i32,
        taps: i32,
        group_size: i32,
        delta_row_stride: i32,
        output_fp32: i32,
        in_scale: f32,
        out_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dflash2_dynamic_grouped_conv_scaled
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dflash2_dynamic_grouped_conv_scaled_fp16",
            })?;
        check_status(
            f(
                x_in,
                base,
                delta,
                x_row_scales,
                y_out,
                num_rows,
                block_size,
                hidden_size,
                taps,
                group_size,
                delta_row_stride,
                output_fp32,
                in_scale,
                out_scale,
                stream,
            ),
            "sm75_dflash2_dynamic_grouped_conv_scaled_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_residual_rmsnorm_bf16_f32(
        &self,
        x: *const c_void,
        residual_in: *const f32,
        weight: *const c_void,
        out_f16: *mut c_void,
        residual_out: *mut f32,
        num_rows: i64,
        hidden_size: i32,
        eps: f32,
        x_is_fp32: i32,
        x_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dflash2_residual_rmsnorm_bf16_f32
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dflash2_residual_rmsnorm_bf16_f32",
            })?;
        check_status(
            f(
                x,
                residual_in,
                weight,
                out_f16,
                residual_out,
                num_rows,
                hidden_size,
                eps,
                x_is_fp32,
                x_scale,
                stream,
            ),
            "sm75_dflash2_residual_rmsnorm_bf16_f32",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_swa_attn_scaled_fp16(
        &self,
        q_block: *const c_void,
        k_block: *const c_void,
        v_block: *const c_void,
        k_ring: *const c_void,
        v_ring: *const c_void,
        seq_slots: *const i32,
        ctx_lens: *const i32,
        sink_bias: *const f32,
        out_block: *mut c_void,
        batch_size: i32,
        block_size: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        window_size: i32,
        causal: i32,
        softmax_scale: f32,
        out_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dflash2_swa_attn_scaled
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dflash2_swa_attn_scaled_fp16",
            })?;
        check_status(
            f(
                q_block,
                k_block,
                v_block,
                k_ring,
                v_ring,
                seq_slots,
                ctx_lens,
                sink_bias,
                out_block,
                batch_size,
                block_size,
                q_heads,
                kv_heads,
                head_dim,
                window_size,
                causal,
                softmax_scale,
                out_scale,
                stream,
            ),
            "sm75_dflash2_swa_attn_scaled_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_mlp_encode_bf16_fp16(
        &self,
        gate_up: *const c_void,
        payload_out: *mut c_void,
        scales_out: *mut f32,
        num_rows: i64,
        inter_local: i32,
        activation_gain: f32,
        payload_limit: f32,
        down_proj_l2_bound: f32,
        accumulation_limit: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dflash2_mlp_encode_bf16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dflash2_mlp_encode_bf16_fp16",
            })?;
        check_status(
            f(
                gate_up,
                payload_out,
                scales_out,
                num_rows,
                inter_local,
                activation_gain,
                payload_limit,
                down_proj_l2_bound,
                accumulation_limit,
                stream,
            ),
            "sm75_dflash2_mlp_encode_bf16_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_mlp_sync_scales_fp16(
        &self,
        payload_inout: *mut c_void,
        local_scales: *const f32,
        gathered_scales: *const f32,
        shared_scales_out: *mut f32,
        num_rows: i64,
        inter_local: i32,
        world_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dflash2_mlp_sync_scales
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dflash2_mlp_sync_scales_fp16",
            })?;
        check_status(
            f(
                payload_inout,
                local_scales,
                gathered_scales,
                shared_scales_out,
                num_rows,
                inter_local,
                world_size,
                stream,
            ),
            "sm75_dflash2_mlp_sync_scales_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_all_edges_partial_f32(
        &self,
        anchor_ids: *const i32,
        cand_ids: *const i32,
        hidden_proj: *const c_void,
        pred_codebook: *const c_void,
        succ_codebook: *const c_void,
        out_partial: *mut f32,
        batch_size: i32,
        num_steps: i32,
        top_k: i32,
        rank_local: i32,
        vocab_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dflash2_all_edges_partial
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dflash2_all_edges_partial_f32",
            })?;
        check_status(
            f(
                anchor_ids,
                cand_ids,
                hidden_proj,
                pred_codebook,
                succ_codebook,
                out_partial,
                batch_size,
                num_steps,
                top_k,
                rank_local,
                vocab_size,
                stream,
            ),
            "sm75_dflash2_all_edges_partial_f32",
        )
    }

    #[inline]
    pub fn has_p2p_dma_collectives(&self) -> bool {
        self.fn_p2p_dma_allgather_fp16.is_some() && self.fn_p2p_dma_reducescatter_fp16.is_some()
    }

    /// # Safety
    /// All device pointers (`local_input`, `output`, `dev_peer_flag_ptrs`, `local_staging`,
    /// `local_flags`), host UVA table `host_peer_bufs`, and `stream` must be valid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_dma_allgather_fp16(
        &self,
        local_input: *const c_void,
        output: *mut c_void,
        host_peer_bufs: *const u64,
        dev_peer_flag_ptrs: *const u64,
        local_staging: *mut c_void,
        local_flags: *mut u32,
        epoch_val: u64,
        shard_elems: i64,
        slot_stride_elems: i64,
        world_size: i32,
        rank: i32,
        pix_group_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_dma_allgather_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_dma_allgather_fp16",
            })?;
        check_status(
            f(
                local_input,
                output,
                host_peer_bufs,
                dev_peer_flag_ptrs,
                local_staging,
                local_flags,
                epoch_val,
                shard_elems,
                slot_stride_elems,
                world_size,
                rank,
                pix_group_size,
                stream,
            ),
            "sm75_p2p_dma_allgather_fp16",
        )
    }

    /// # Safety
    /// All device pointers (`local_input`, `output`, `dev_peer_flag_ptrs`, `local_staging`,
    /// `local_flags`), host UVA table `host_peer_bufs`, and `stream` must be valid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_dma_reducescatter_fp16(
        &self,
        local_input: *const c_void,
        output: *mut c_void,
        host_peer_bufs: *const u64,
        dev_peer_flag_ptrs: *const u64,
        local_staging: *mut c_void,
        local_flags: *mut u32,
        epoch_val: u64,
        shard_elems: i64,
        slot_stride_elems: i64,
        world_size: i32,
        rank: i32,
        pix_group_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_dma_reducescatter_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_dma_reducescatter_fp16",
            })?;
        check_status(
            f(
                local_input,
                output,
                host_peer_bufs,
                dev_peer_flag_ptrs,
                local_staging,
                local_flags,
                epoch_val,
                shard_elems,
                slot_stride_elems,
                world_size,
                rank,
                pix_group_size,
                stream,
            ),
            "sm75_p2p_dma_reducescatter_fp16",
        )
    }

    /* ===================================================================== */
    /* 11p. R1-B (Contract C-R1B): SM75 Native INT8 Group128 Humming & GEMV  */
    /* ===================================================================== */

    #[inline]
    pub fn has_humming_int8_gemm(&self) -> bool {
        self.fn_humming_gemm_int8_group128.is_some()
            && self.humming_int8_registered_kernel_count() > 0
    }

    #[inline]
    pub fn humming_int8_registered_kernel_count(&self) -> i32 {
        self.fn_humming_int8_kernel_count
            .map(|f| unsafe { f() })
            .unwrap_or(0)
    }

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid.
    pub unsafe fn humming_gemm_int8_group128(
        &self,
        args: &Sm75HummingInt8GemmArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_humming_gemm_int8_group128
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_humming_gemm_int8_group128",
            })?;
        check_status(f(args, stream), "sm75_humming_gemm_int8_group128")
    }

    /// # Safety
    /// `launch_fn_ptr` must match `Sm75HummingInt8LaunchFn` and `symbol_name` must be
    /// either null or a NUL-terminated string valid for the lifetime of the library.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn humming_register_int8_fallback_kernel(
        &self,
        gemm_kind: i32,
        num_experts: u32,
        shape_n: u32,
        shape_k: u32,
        use_routed_scale: i32,
        use_stream_k: i32,
        block_m: u32,
        block_n: u32,
        block_k: u32,
        launch_fn_ptr: *mut c_void,
        symbol_name: *const c_char,
    ) -> Result<()> {
        let f = self
            .fn_humming_register_int8_fallback
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_humming_register_int8_fallback_kernel",
            })?;
        check_status(
            f(
                gemm_kind,
                num_experts,
                shape_n,
                shape_k,
                use_routed_scale,
                use_stream_k,
                block_m,
                block_n,
                block_k,
                launch_fn_ptr,
                symbol_name,
            ),
            "sm75_humming_register_int8_fallback_kernel",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn int8_gemv_w8a8_group128(
        &self,
        a_int8: *const i8,
        a_scale: *const f32,
        b_flat: *const i8,
        b_scale: *const f32,
        c_fp16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        bs_is_humming_layout: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_int8_gemv_w8a8_group128
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_int8_gemv_w8a8_group128",
            })?;
        check_status(
            f(
                a_int8,
                a_scale,
                b_flat,
                b_scale,
                c_fp16,
                m,
                n,
                k,
                bs_is_humming_layout,
                stream,
            ),
            "sm75_int8_gemv_w8a8_group128",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn int8_gemv_w8a16_group128(
        &self,
        a_fp16: *const c_void,
        b_flat: *const i8,
        b_scale: *const f32,
        c_fp16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        bs_is_humming_layout: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_int8_gemv_w8a16_group128
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_int8_gemv_w8a16_group128",
            })?;
        check_status(
            f(
                a_fp16,
                b_flat,
                b_scale,
                c_fp16,
                m,
                n,
                k,
                bs_is_humming_layout,
                stream,
            ),
            "sm75_int8_gemv_w8a16_group128",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn quantize_dynamic_group128_fp16_to_int8(
        &self,
        x_fp16: *const c_void,
        q_out: *mut i8,
        s_out: *mut f32,
        m: i32,
        k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_quantize_dynamic_group128_fp16_to_int8
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_quantize_dynamic_group128_fp16_to_int8",
            })?;
        check_status(
            f(x_fp16, q_out, s_out, m, k, stream),
            "sm75_quantize_dynamic_group128_fp16_to_int8",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rmsnorm_to_int8_g128(
        &self,
        x_fp16: *const c_void,
        norm_weight_fp16: *const c_void,
        q_out: *mut i8,
        s_out: *mut f32,
        m: i32,
        k: i32,
        eps: f32,
        add_unit_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_rmsnorm_to_int8_g128.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_rmsnorm_to_int8_g128",
        })?;
        check_status(
            f(
                x_fp16,
                norm_weight_fp16,
                q_out,
                s_out,
                m,
                k,
                eps,
                add_unit_offset,
                stream,
            ),
            "sm75_rmsnorm_to_int8_g128",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_mix_to_int8_g128(
        &self,
        streams_in_fp16: *const c_void,
        alpha_pre: *const f32,
        beta_pre: *const f32,
        norm_weight_fp16: *const c_void,
        q_out: *mut i8,
        s_out: *mut f32,
        m: i32,
        k: i32,
        hc_count: i32,
        eps: f32,
        add_unit_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_mix_to_int8_g128.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_mix_to_int8_g128",
        })?;
        check_status(
            f(
                streams_in_fp16,
                alpha_pre,
                beta_pre,
                norm_weight_fp16,
                q_out,
                s_out,
                m,
                k,
                hc_count,
                eps,
                add_unit_offset,
                stream,
            ),
            "sm75_hc_mix_to_int8_g128",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn silu_mul_to_int8_g128(
        &self,
        gate_up_fp16: *const c_void,
        q_out: *mut i8,
        s_out: *mut f32,
        m: i32,
        inter_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_silu_mul_to_int8_g128.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_silu_mul_to_int8_g128",
        })?;
        check_status(
            f(gate_up_fp16, q_out, s_out, m, inter_size, stream),
            "sm75_silu_mul_to_int8_g128",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn int8_repack_flat_weight(
        &self,
        src_rowmajor: *const i8,
        dst_flat: *mut i8,
        num_experts: i32,
        n: i32,
        k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_int8_repack_flat_weight
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_int8_repack_flat_weight",
            })?;
        check_status(
            f(src_rowmajor, dst_flat, num_experts, n, k, stream),
            "sm75_int8_repack_flat_weight",
        )
    }

    /* ===================================================================== */
    /* 11q. R1-B.2 (Contract C-R1B.2): Fused HC W8A16 GEMV & INT8 Quant      */
    /* ===================================================================== */

    #[inline]
    pub fn has_hc_fused_int8_kernels(&self) -> bool {
        self.fn_hc_down_inj_gemv_w8a16.is_some()
            && self.fn_hc_up_gate_mix_gemv_w8a16.is_some()
            && self.fn_hc_combine_norm_to_int8_g128.is_some()
            && self.fn_hc_silu_div_to_int8_g128.is_some()
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_down_inj_gemv_w8a16(
        &self,
        x_norm_fp16: *const c_void,
        w_down_flat: *const i8,
        w_down_scale: *const f32,
        w_inj_fp16: *const c_void,
        down_partial_fp32: *mut f32,
        out_inj_fp16: *mut c_void,
        m: i32,
        hc_hidden: i32,
        lowrank: i32,
        hc_count: i32,
        bs_is_humming_layout: i32,
        split_k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_hc_down_inj_gemv_w8a16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_hc_down_inj_gemv_w8a16",
            })?;
        check_status(
            f(
                x_norm_fp16,
                w_down_flat,
                w_down_scale,
                w_inj_fp16,
                down_partial_fp32,
                out_inj_fp16,
                m,
                hc_hidden,
                lowrank,
                hc_count,
                bs_is_humming_layout,
                split_k,
                stream,
            ),
            "sm75_hc_down_inj_gemv_w8a16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_up_gate_mix_gemv_w8a16(
        &self,
        down_partial_fp32: *const f32,
        w_up_flat: *const i8,
        w_up_scale: *const f32,
        x_norm_fp16: *const c_void,
        out_block_in_fp16: *mut c_void,
        m: i32,
        hidden_size: i32,
        lowrank: i32,
        hc_count: i32,
        bs_is_humming_layout: i32,
        split_k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_hc_up_gate_mix_gemv_w8a16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_hc_up_gate_mix_gemv_w8a16",
            })?;
        check_status(
            f(
                down_partial_fp32,
                w_up_flat,
                w_up_scale,
                x_norm_fp16,
                out_block_in_fp16,
                m,
                hidden_size,
                lowrank,
                hc_count,
                bs_is_humming_layout,
                split_k,
                stream,
            ),
            "sm75_hc_up_gate_mix_gemv_w8a16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_combine_norm_to_int8_g128(
        &self,
        residual_fp16: *const c_void,
        block_out_fp16: *const c_void,
        inj_logits_fp16: *const c_void,
        norm_weight_fp16: *const c_void,
        out_res_fp16: *mut c_void,
        x_norm_fp16_out: *mut c_void,
        q_out: *mut i8,
        s_out: *mut f32,
        m: i32,
        hidden_size: i32,
        hc_count: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_hc_combine_norm_to_int8_g128
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_hc_combine_norm_to_int8_g128",
            })?;
        check_status(
            f(
                residual_fp16,
                block_out_fp16,
                inj_logits_fp16,
                norm_weight_fp16,
                out_res_fp16,
                x_norm_fp16_out,
                q_out,
                s_out,
                m,
                hidden_size,
                hc_count,
                eps,
                stream,
            ),
            "sm75_hc_combine_norm_to_int8_g128",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_silu_div_to_int8_g128(
        &self,
        down_fp16: *const c_void,
        q_out: *mut i8,
        s_out: *mut f32,
        m: i32,
        lowrank: i32,
        hc_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_hc_silu_div_to_int8_g128
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_hc_silu_div_to_int8_g128",
            })?;
        check_status(
            f(down_fp16, q_out, s_out, m, lowrank, hc_count, stream),
            "sm75_hc_silu_div_to_int8_g128",
        )
    }

    /* ===================================================================== */
    /* 11r. v0.3.0 Wave W2 (Contract C-V030-W2): SM75 Tensor-Core Kernels    */
    /* ===================================================================== */

    /// True when all 11 v0.3.0 Wave W2 (`§11r`) C-ABI symbols are exported by this `.so`.
    #[inline]
    pub fn has_v030_kernels(&self) -> bool {
        self.has_fused_qknorm_rope_kv_store()
            && self.has_gdn_wy_prefill()
            && self.has_fa2_d256_paged_prefill()
            && self.has_skinny_moe_nvfp4()
            && self.has_transposed_tc_gemm()
            && self.has_qsa_union_scorer()
    }

    #[inline]
    pub fn has_fused_qknorm_rope_kv_store(&self) -> bool {
        self.fn_fused_qknorm_rope_kv_store.is_some()
    }

    #[inline]
    pub fn has_gdn_wy_prefill(&self) -> bool {
        self.fn_gdn_wy_prep_ap_fp16.is_some() && self.fn_gdn_wy_recurrent_o_fp16.is_some()
    }

    #[inline]
    pub fn has_fa2_d256_paged_prefill(&self) -> bool {
        self.fn_fa2_d256_paged_prefill_fp16.is_some()
    }

    #[inline]
    pub fn has_skinny_moe_nvfp4(&self) -> bool {
        self.fn_nvfp4_repack_vec4.is_some()
            && self.fn_skinny_moe_nvfp4_w13_swiglu.is_some()
            && self.fn_skinny_moe_nvfp4_w2_shared_reduce.is_some()
    }

    #[inline]
    pub fn has_transposed_tc_gemm(&self) -> bool {
        self.fn_transposed_tc_gemm_fp16_m2_8.is_some()
            && self.fn_transposed_tc_gemm_int8_g128_m2_8.is_some()
    }

    #[inline]
    pub fn has_qsa_union_scorer(&self) -> bool {
        self.fn_qsa_union_page_verify_m2_8.is_some() && self.fn_qsa_scorer_hmma_m16n8k8.is_some()
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fused_qknorm_rope_kv_store(
        &self,
        q_inout: *mut c_void,
        k_in: *const c_void,
        v_in: *const c_void,
        q_norm_weight: *const c_void,
        k_norm_weight: *const c_void,
        positions: *const i32,
        slot_mapping: *const i64,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        num_tokens: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        rotary_dim: i32,
        page_size: i32,
        kv_format: i32,
        add_unit_offset: i32,
        rms_eps: f32,
        rope_theta: f32,
        k_scale: f32,
        v_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_fused_qknorm_rope_kv_store
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_fused_qknorm_rope_kv_store",
            })?;
        check_status(
            f(
                q_inout,
                k_in,
                v_in,
                q_norm_weight,
                k_norm_weight,
                positions,
                slot_mapping,
                k_cache,
                v_cache,
                num_tokens,
                num_q_heads,
                num_kv_heads,
                head_dim,
                rotary_dim,
                page_size,
                kv_format,
                add_unit_offset,
                rms_eps,
                rope_theta,
                k_scale,
                v_scale,
                stream,
            ),
            "sm75_fused_qknorm_rope_kv_store",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_wy_prep_ap_fp16(
        &self,
        q: *const c_void,
        k: *const c_void,
        beta: *const f32,
        g_in: *const f32,
        g_cumsum_out: *mut f32,
        a_bar_out: *mut c_void,
        p_out: *mut c_void,
        cu_seqlens: *const i32,
        chunk_indices: *const i32,
        total_tokens: i32,
        num_seqs: i32,
        nt_total: i32,
        h: i32,
        hg: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_wy_prep_ap_fp16.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_gdn_wy_prep_ap_fp16",
        })?;
        check_status(
            f(
                q,
                k,
                beta,
                g_in,
                g_cumsum_out,
                a_bar_out,
                p_out,
                cu_seqlens,
                chunk_indices,
                total_tokens,
                num_seqs,
                nt_total,
                h,
                hg,
                stream,
            ),
            "sm75_gdn_wy_prep_ap_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_wy_recurrent_o_fp16(
        &self,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        a_bar: *const c_void,
        p_mat: *const c_void,
        g_cumsum: *const f32,
        h_state_in: *const f32,
        out: *mut c_void,
        h_state_out: *mut f32,
        cu_seqlens: *const i32,
        state_indices: *const i32,
        ckpt_state: *mut f32,
        ckpt_offsets: *const i32,
        state_stride_seq: i64,
        scale: f32,
        total_tokens: i32,
        num_seqs: i32,
        h: i32,
        hg: i32,
        v_dim: i32,
        bv_hint: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_wy_recurrent_o_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_wy_recurrent_o_fp16",
            })?;
        check_status(
            f(
                q,
                k,
                v,
                a_bar,
                p_mat,
                g_cumsum,
                h_state_in,
                out,
                h_state_out,
                cu_seqlens,
                state_indices,
                ckpt_state,
                ckpt_offsets,
                state_stride_seq,
                scale,
                total_tokens,
                num_seqs,
                h,
                hg,
                v_dim,
                bv_hint,
                stream,
            ),
            "sm75_gdn_wy_recurrent_o_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fa2_d256_paged_prefill_fp16(
        &self,
        q: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        cu_seqlens_q: *const i32,
        block_table: *const i32,
        seq_lens_kv: *const i32,
        kv_lut: *const c_void,
        gate_opt: *const c_void,
        output: *mut c_void,
        lse_opt: *mut f32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        batch_size: i32,
        num_qo_tokens: i32,
        num_qo_heads: i32,
        num_kv_heads: i32,
        page_size: i32,
        max_blocks_per_seq: i32,
        window_left: i32,
        kv_dtype: i32,
        causal: i32,
        lse_is_base_e: i32,
        output_is_fp32: i32,
        softmax_scale: f32,
        output_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_fa2_d256_paged_prefill_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_fa2_d256_paged_prefill_fp16",
            })?;
        check_status(
            f(
                q,
                k_cache,
                v_cache,
                cu_seqlens_q,
                block_table,
                seq_lens_kv,
                kv_lut,
                gate_opt,
                output,
                lse_opt,
                workspace,
                workspace_bytes,
                batch_size,
                num_qo_tokens,
                num_qo_heads,
                num_kv_heads,
                page_size,
                max_blocks_per_seq,
                window_left,
                kv_dtype,
                causal,
                lse_is_base_e,
                output_is_fp32,
                softmax_scale,
                output_scale,
                stream,
            ),
            "sm75_fa2_d256_paged_prefill_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_repack_vec4(
        &self,
        src_qweight: *const u8,
        src_scale: *const u8,
        dst_qweight_vec4: *mut c_void,
        dst_scale_vec4: *mut c_void,
        num_experts: i32,
        n: i32,
        k: i32,
        interleave_gate_up: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_nvfp4_repack_vec4.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_nvfp4_repack_vec4",
        })?;
        check_status(
            f(
                src_qweight,
                src_scale,
                dst_qweight_vec4,
                dst_scale_vec4,
                num_experts,
                n,
                k,
                interleave_gate_up,
                stream,
            ),
            "sm75_nvfp4_repack_vec4",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn skinny_moe_nvfp4_w13_swiglu(
        &self,
        a_fp16: *const c_void,
        w13_vec4: *const c_void,
        w13_scale_vec4: *const c_void,
        w13_scale2: *const f32,
        sorted_ids: *const u32,
        expert_ids: *const u32,
        num_tokens_padded: *const u32,
        compact_src_tokens: *const i32,
        out_act_fp16: *mut c_void,
        max_blocks: i32,
        block_size: i32,
        compact_cap: i32,
        num_local_experts: i32,
        inter_size: i32,
        hidden_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_skinny_moe_nvfp4_w13_swiglu
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_skinny_moe_nvfp4_w13_swiglu",
            })?;
        check_status(
            f(
                a_fp16,
                w13_vec4,
                w13_scale_vec4,
                w13_scale2,
                sorted_ids,
                expert_ids,
                num_tokens_padded,
                compact_src_tokens,
                out_act_fp16,
                max_blocks,
                block_size,
                compact_cap,
                num_local_experts,
                inter_size,
                hidden_size,
                stream,
            ),
            "sm75_skinny_moe_nvfp4_w13_swiglu",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn skinny_moe_nvfp4_w2_shared_reduce(
        &self,
        act_fp16: *const c_void,
        w2_vec4: *const c_void,
        w2_scale_vec4: *const c_void,
        w2_scale2: *const f32,
        sorted_ids: *const u32,
        expert_ids: *const u32,
        num_tokens_padded: *const u32,
        compact_src_tokens: *const i32,
        compact_weights: *const f32,
        shared_out_fp16: *const c_void,
        shared_gate_logit: *const c_void,
        out_hidden_fp16: *mut c_void,
        num_tokens: i32,
        top_k: i32,
        max_blocks: i32,
        block_size: i32,
        compact_cap: i32,
        num_local_experts: i32,
        hidden_size: i32,
        inter_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_skinny_moe_nvfp4_w2_shared_reduce
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_skinny_moe_nvfp4_w2_shared_reduce",
            })?;
        check_status(
            f(
                act_fp16,
                w2_vec4,
                w2_scale_vec4,
                w2_scale2,
                sorted_ids,
                expert_ids,
                num_tokens_padded,
                compact_src_tokens,
                compact_weights,
                shared_out_fp16,
                shared_gate_logit,
                out_hidden_fp16,
                num_tokens,
                top_k,
                max_blocks,
                block_size,
                compact_cap,
                num_local_experts,
                hidden_size,
                inter_size,
                stream,
            ),
            "sm75_skinny_moe_nvfp4_w2_shared_reduce",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn transposed_tc_gemm_fp16_m2_8(
        &self,
        a_fp16: *const c_void,
        b_fp16_rowmajor: *const c_void,
        c_fp16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_transposed_tc_gemm_fp16_m2_8
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_transposed_tc_gemm_fp16_m2_8",
            })?;
        check_status(
            f(a_fp16, b_fp16_rowmajor, c_fp16, m, n, k, stream),
            "sm75_transposed_tc_gemm_fp16_m2_8",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn transposed_tc_gemm_int8_g128_m2_8(
        &self,
        a_int8: *const i8,
        a_scale: *const f32,
        b_flat: *const i8,
        b_scale: *const f32,
        c_fp16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        bs_is_humming_layout: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_transposed_tc_gemm_int8_g128_m2_8
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_transposed_tc_gemm_int8_g128_m2_8",
            })?;
        check_status(
            f(
                a_int8,
                a_scale,
                b_flat,
                b_scale,
                c_fp16,
                m,
                n,
                k,
                bs_is_humming_layout,
                stream,
            ),
            "sm75_transposed_tc_gemm_int8_g128_m2_8",
        )
    }

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid for the active CUDA context.
    pub unsafe fn qsa_union_page_verify_m2_8(
        &self,
        args: &Sm75QsaPagedArgs,
        group_query_len: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_union_page_verify_m2_8
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_union_page_verify_m2_8",
            })?;
        check_status(
            f(args, group_query_len, stream),
            "sm75_qsa_union_page_verify_m2_8",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_scorer_hmma_m16n8k8(
        &self,
        q_idx: *const c_void,
        compressed_k_cache: *const c_void,
        comp_block_table: *const i32,
        token_to_req: *const i32,
        visible_blocks: *const i32,
        index_weights: *const f32,
        scores_out: *mut f32,
        num_tokens: i32,
        num_reqs: i32,
        decode_query_len: i32,
        idx_heads: i32,
        idx_dim: i32,
        page_size: i32,
        comp_table_width: i32,
        max_comp_blocks: i32,
        scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_scorer_hmma_m16n8k8
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_scorer_hmma_m16n8k8",
            })?;
        check_status(
            f(
                q_idx,
                compressed_k_cache,
                comp_block_table,
                token_to_req,
                visible_blocks,
                index_weights,
                scores_out,
                num_tokens,
                num_reqs,
                decode_query_len,
                idx_heads,
                idx_dim,
                page_size,
                comp_table_width,
                max_comp_blocks,
                scale,
                stream,
            ),
            "sm75_qsa_scorer_hmma_m16n8k8",
        )
    }

    /* ===================================================================== */
    /* 11s. v0.3.0 Wave W3 (Contract C-V030-W3): Spec/Graph P2P & MTP4       */
    /* ===================================================================== */

    /// True when all 3 Wave W3-N1 (`spec_graph_p2p_sm75.cu`) C-ABI symbols are exported.
    #[inline]
    pub fn has_spec_graph_p2p(&self) -> bool {
        self.has_p2p_top1_reduce_fp16()
            && self.has_p2p_spec_selector_graph()
            && self.has_lm_head_int4_qpn4_certify_fp16()
    }

    #[inline]
    pub fn has_p2p_top1_reduce_fp16(&self) -> bool {
        self.fn_p2p_top1_reduce_fp16.is_some()
    }

    #[inline]
    pub fn has_p2p_spec_selector_graph(&self) -> bool {
        self.fn_p2p_spec_selector_graph.is_some()
    }

    #[inline]
    pub fn has_lm_head_int4_qpn4_certify_fp16(&self) -> bool {
        self.fn_lm_head_int4_qpn4_certify_fp16.is_some()
    }

    /// True when all 3 Wave W3-N2 (`mtp_supergraph_sm75.cu`) C-ABI symbols are exported.
    #[inline]
    pub fn has_mtp_supergraph(&self) -> bool {
        self.has_mtp_advance_draft_step()
            && self.has_mtp_sync_compact()
            && self.has_lm_head_hot_vocab_nvfp4()
    }

    #[inline]
    pub fn has_mtp_advance_draft_step(&self) -> bool {
        self.fn_mtp_advance_draft_step.is_some()
    }

    #[inline]
    pub fn has_mtp_sync_compact(&self) -> bool {
        self.fn_mtp_sync_compact.is_some()
    }

    #[inline]
    pub fn has_lm_head_hot_vocab_nvfp4(&self) -> bool {
        self.fn_lm_head_hot_vocab_nvfp4.is_some()
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_top1_reduce_fp16(
        &self,
        local_best_ids: *const i32,
        local_best_vals: *const f32,
        global_best_ids: *mut i32,
        global_best_vals: *mut f32,
        peer_buf_ptrs: *const u64,
        peer_flag_ptrs: *const u64,
        local_staging: *mut c_void,
        local_flags: *mut u32,
        epoch_ptr: *mut u64,
        num_rows: i32,
        world_size: i32,
        rank: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_top1_reduce_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_top1_reduce_fp16",
            })?;
        check_status(
            f(
                local_best_ids,
                local_best_vals,
                global_best_ids,
                global_best_vals,
                peer_buf_ptrs,
                peer_flag_ptrs,
                local_staging,
                local_flags,
                epoch_ptr,
                num_rows,
                world_size,
                rank,
                stream,
            ),
            "sm75_p2p_top1_reduce_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_spec_selector_graph(
        &self,
        anchor_ids: *const i32,
        local_topk_ids: *const i32,
        local_topk_vals: *const f32,
        hidden_proj_fp16: *const c_void,
        pred_codebook_fp16: *const c_void,
        succ_codebook_fp16: *const c_void,
        out_draft_tokens: *mut i32,
        out_cand_ids: *mut i32,
        scratch_edges_f32: *mut f32,
        peer_buf_ptrs: *const u64,
        peer_flag_ptrs: *const u64,
        local_staging: *mut c_void,
        local_flags: *mut u32,
        epoch_ptr: *mut u64,
        batch_size: i32,
        num_steps: i32,
        top_k: i32,
        eff_top_k: i32,
        rank_local: i32,
        vocab_size: i32,
        output_multiplier: f32,
        logit_softcap: f32,
        path_mode: i32,
        world_size: i32,
        rank: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_spec_selector_graph
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_spec_selector_graph",
            })?;
        check_status(
            f(
                anchor_ids,
                local_topk_ids,
                local_topk_vals,
                hidden_proj_fp16,
                pred_codebook_fp16,
                succ_codebook_fp16,
                out_draft_tokens,
                out_cand_ids,
                scratch_edges_f32,
                peer_buf_ptrs,
                peer_flag_ptrs,
                local_staging,
                local_flags,
                epoch_ptr,
                batch_size,
                num_steps,
                top_k,
                eff_top_k,
                rank_local,
                vocab_size,
                output_multiplier,
                logit_softcap,
                path_mode,
                world_size,
                rank,
                stream,
            ),
            "sm75_p2p_spec_selector_graph",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lm_head_int4_qpn4_certify_fp16(
        &self,
        a_fp16: *const c_void,
        qweight_qpn4: *const u8,
        w_scale_qpn4_fp16: *const c_void,
        certify_weight: *const c_void,
        certify_scale_opt: *const f32,
        out_best_ids: *mut i32,
        out_best_vals: *mut f32,
        out_top64_ids: *mut i32,
        out_top64_vals: *mut f32,
        out_logits_fp16_opt: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: i32,
        m: i32,
        n: i32,
        k: i32,
        vocab_offset: i32,
        certify_weight_kind: i32,
        certify_bs_is_humming_layout: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_lm_head_int4_qpn4_certify_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_lm_head_int4_qpn4_certify_fp16",
            })?;
        check_status(
            f(
                a_fp16,
                qweight_qpn4,
                w_scale_qpn4_fp16,
                certify_weight,
                certify_scale_opt,
                out_best_ids,
                out_best_vals,
                out_top64_ids,
                out_top64_vals,
                out_logits_fp16_opt,
                workspace,
                workspace_bytes,
                m,
                n,
                k,
                vocab_offset,
                certify_weight_kind,
                certify_bs_is_humming_layout,
                stream,
            ),
            "sm75_lm_head_int4_qpn4_certify_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mtp_advance_draft_step(
        &self,
        step_token_ids: *const i32,
        draft_tokens_out: *mut i32,
        cur_token_ids: *mut i32,
        cur_positions: *mut i32,
        cur_kv_lens: *mut i32,
        cur_ring_pos: *mut i32,
        cur_kv_slots: *mut i64,
        seq_slots: *const i32,
        next_hidden_in: *const c_void,
        cur_hidden_out: *mut c_void,
        batch_size: i32,
        num_spec_tokens: i32,
        step_idx: i32,
        window_tokens: i32,
        hidden_elems: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_mtp_advance_draft_step
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_mtp_advance_draft_step",
            })?;
        check_status(
            f(
                step_token_ids,
                draft_tokens_out,
                cur_token_ids,
                cur_positions,
                cur_kv_lens,
                cur_ring_pos,
                cur_kv_slots,
                seq_slots,
                next_hidden_in,
                cur_hidden_out,
                batch_size,
                num_spec_tokens,
                step_idx,
                window_tokens,
                hidden_elems,
                stream,
            ),
            "sm75_mtp_advance_draft_step",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mtp_sync_compact(
        &self,
        target_hidden: *const c_void,
        target_pred_tokens: *const i32,
        row_offsets: *const i32,
        accepted_lens: *const i32,
        seq_slots: *const i32,
        start_positions: *const i32,
        slot_kv_lens_inout: *mut i32,
        slot_ring_pos_inout: *mut i32,
        compact_hidden_out: *mut c_void,
        anchor_tokens_out: *mut i32,
        out_positions: *mut i32,
        out_kv_lens: *mut i32,
        out_ring_pos: *mut i32,
        out_kv_slots: *mut i64,
        batch_size: i32,
        total_target_rows: i32,
        max_seq_slots: i32,
        window_tokens: i32,
        hidden_elems: i32,
        max_preserved_drafts: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_mtp_sync_compact.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_mtp_sync_compact",
        })?;
        check_status(
            f(
                target_hidden,
                target_pred_tokens,
                row_offsets,
                accepted_lens,
                seq_slots,
                start_positions,
                slot_kv_lens_inout,
                slot_ring_pos_inout,
                compact_hidden_out,
                anchor_tokens_out,
                out_positions,
                out_kv_lens,
                out_ring_pos,
                out_kv_slots,
                batch_size,
                total_target_rows,
                max_seq_slots,
                window_tokens,
                hidden_elems,
                max_preserved_drafts,
                stream,
            ),
            "sm75_mtp_sync_compact",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lm_head_hot_vocab_nvfp4(
        &self,
        x_fp16: *const c_void,
        w_hot_nvfp4: *const c_void,
        w_hot_scale: *const c_void,
        w_scale2: *const f32,
        hot_to_global_ids: *const i32,
        logits_out_fp16: *mut c_void,
        out_token_ids: *mut i32,
        out_max_vals: *mut f32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        m: i32,
        hot_vocab_size: i32,
        k: i32,
        vocab_offset: i32,
        w_is_vec4: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_lm_head_hot_vocab_nvfp4
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_lm_head_hot_vocab_nvfp4",
            })?;
        check_status(
            f(
                x_fp16,
                w_hot_nvfp4,
                w_hot_scale,
                w_scale2,
                hot_to_global_ids,
                logits_out_fp16,
                out_token_ids,
                out_max_vals,
                workspace,
                workspace_bytes,
                m,
                hot_vocab_size,
                k,
                vocab_offset,
                w_is_vec4,
                stream,
            ),
            "sm75_lm_head_hot_vocab_nvfp4",
        )
    }

    /* ===================================================================== */
    /* 11t. v0.2.2 Wave M1-N1 (Contract C-V022-MT1): F02/F05/P1-01/P1-02     */
    /* ===================================================================== */

    #[inline]
    pub fn has_skinny_moe_int8_g128_w8a16(&self) -> bool {
        self.fn_skinny_moe_int8_g128_w8a16.is_some()
    }

    #[inline]
    pub fn has_moe_scatter_add_weighted_compact_fp16(&self) -> bool {
        self.fn_moe_scatter_add_weighted_compact_fp16.is_some()
    }

    #[inline]
    pub fn has_fa2_d256_paged_prefill_lse(&self) -> bool {
        self.fn_fa2_d256_paged_prefill_lse_fp16.is_some()
    }

    #[inline]
    pub fn has_p2p_allreduce_fp32_hier(&self) -> bool {
        self.fn_p2p_allreduce_fp32_hier.is_some()
    }

    #[inline]
    pub fn has_p2p_allgather_fp16_hier(&self) -> bool {
        self.fn_p2p_allgather_fp16_hier.is_some()
    }

    #[inline]
    pub fn has_p2p_sm_uva_canary(&self) -> bool {
        self.fn_p2p_sm_uva_canary.is_some()
    }

    #[inline]
    pub fn has_quantize_per_row_i8_fp16(&self) -> bool {
        self.fn_quantize_per_row_i8_fp16.is_some()
    }

    #[inline]
    pub fn has_dequant_i32_per_row_col_to_fp16(&self) -> bool {
        self.fn_dequant_i32_per_row_col_to_fp16.is_some()
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn skinny_moe_int8_g128_w8a16(
        &self,
        d_x_fp16: *const c_void,
        d_w_i8: *const c_void,
        d_w_scale: *const c_void,
        d_expert_ids: *const i32,
        d_row_scales: *const f32,
        d_out_fp16: *mut c_void,
        m_compact: i32,
        n: i32,
        k: i32,
        num_experts: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_skinny_moe_int8_g128_w8a16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_skinny_moe_int8_g128_w8a16",
            })?;
        check_status(
            f(
                d_x_fp16,
                d_w_i8,
                d_w_scale,
                d_expert_ids,
                d_row_scales,
                d_out_fp16,
                m_compact,
                n,
                k,
                num_experts,
                stream,
            ),
            "sm75_skinny_moe_int8_g128_w8a16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_scatter_add_weighted_compact_fp16(
        &self,
        d_w2_raw_fp16: *const c_void,
        d_compact_weights: *const f32,
        d_compact_token_idx: *const i32,
        d_out_fp16: *mut c_void,
        m_compact: i32,
        hidden_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_scatter_add_weighted_compact_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_scatter_add_weighted_compact_fp16",
            })?;
        check_status(
            f(
                d_w2_raw_fp16,
                d_compact_weights,
                d_compact_token_idx,
                d_out_fp16,
                m_compact,
                hidden_size,
                stream,
            ),
            "sm75_moe_scatter_add_weighted_compact_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fa2_d256_paged_prefill_lse_fp16(
        &self,
        q: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        cu_seqlens_q: *const i32,
        block_table: *const i32,
        seq_lens_kv: *const i32,
        token_vis_lens_opt: *const i32,
        kv_lut: *const c_void,
        gate_opt: *const c_void,
        output: *mut c_void,
        d_out_lse_fp32: *mut f32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        batch_size: i32,
        num_qo_tokens: i32,
        num_qo_heads: i32,
        num_kv_heads: i32,
        page_size: i32,
        max_blocks_per_seq: i32,
        window_left: i32,
        kv_dtype: i32,
        causal: i32,
        output_is_fp32: i32,
        softmax_scale: f32,
        output_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_fa2_d256_paged_prefill_lse_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_fa2_d256_paged_prefill_lse_fp16",
            })?;
        check_status(
            f(
                q,
                k_cache,
                v_cache,
                cu_seqlens_q,
                block_table,
                seq_lens_kv,
                token_vis_lens_opt,
                kv_lut,
                gate_opt,
                output,
                d_out_lse_fp32,
                workspace,
                workspace_bytes,
                batch_size,
                num_qo_tokens,
                num_qo_heads,
                num_kv_heads,
                page_size,
                max_blocks_per_seq,
                window_left,
                kv_dtype,
                causal,
                output_is_fp32,
                softmax_scale,
                output_scale,
                stream,
            ),
            "sm75_fa2_d256_paged_prefill_lse_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_allreduce_fp32_hier(
        &self,
        local_input: *const f32,
        output: *mut f32,
        peer_buf_ptrs: *const u64,
        peer_flag_ptrs: *const u64,
        local_staging: *mut f32,
        local_flags: *mut u32,
        epoch: *mut u64,
        elems: i64,
        world_size: i32,
        rank: i32,
        pix_group_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_allreduce_fp32_hier
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_allreduce_fp32_hier",
            })?;
        check_status(
            f(
                local_input,
                output,
                peer_buf_ptrs,
                peer_flag_ptrs,
                local_staging,
                local_flags,
                epoch,
                elems,
                world_size,
                rank,
                pix_group_size,
                stream,
            ),
            "sm75_p2p_allreduce_fp32_hier",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_allgather_fp16_hier(
        &self,
        local_input: *const c_void,
        output: *mut c_void,
        peer_buf_ptrs: *const u64,
        peer_flag_ptrs: *const u64,
        local_staging: *mut c_void,
        local_flags: *mut u32,
        epoch: *mut u64,
        num_rows: i64,
        local_row_elems: i32,
        world_size: i32,
        rank: i32,
        pix_group_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_allgather_fp16_hier
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_allgather_fp16_hier",
            })?;
        check_status(
            f(
                local_input,
                output,
                peer_buf_ptrs,
                peer_flag_ptrs,
                local_staging,
                local_flags,
                epoch,
                num_rows,
                local_row_elems,
                world_size,
                rank,
                pix_group_size,
                stream,
            ),
            "sm75_p2p_allgather_fp16_hier",
        )
    }

    /// # Safety
    /// `remote_dst` must point to an 8-byte aligned UVA device address on the target peer GPU.
    pub unsafe fn p2p_sm_uva_canary(
        &self,
        remote_dst: *mut u64,
        pattern: u64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_p2p_sm_uva_canary.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_p2p_sm_uva_canary",
        })?;
        check_status(f(remote_dst, pattern, stream), "sm75_p2p_sm_uva_canary")
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    pub unsafe fn quantize_per_row_i8_fp16(
        &self,
        d_x_fp16: *const c_void,
        d_x_i8: *mut i8,
        d_row_scale_f32: *mut f32,
        m: i32,
        k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_quantize_per_row_i8_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_quantize_per_row_i8_fp16",
            })?;
        check_status(
            f(d_x_fp16, d_x_i8, d_row_scale_f32, m, k, stream),
            "sm75_quantize_per_row_i8_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dequant_i32_per_row_col_to_fp16(
        &self,
        d_c_i32: *const i32,
        d_row_scale_f32: *const f32,
        d_col_scale_f32: *const f32,
        d_out_fp16: *mut c_void,
        m: i32,
        n: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dequant_i32_per_row_col_to_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dequant_i32_per_row_col_to_fp16",
            })?;
        check_status(
            f(d_c_i32, d_row_scale_f32, d_col_scale_f32, d_out_fp16, m, n, stream),
            "sm75_dequant_i32_per_row_col_to_fp16",
        )
    }

    /* ===================================================================== */
    /* 12. v0.2.1.0 (Contracts C-001 / C-002 / C-003):                       */
    /*     100% Lossless FP16 P2P, QSA Causal Indexer, Muse-Glimmer D=128    */
    /* ===================================================================== */

    #[inline]
    pub fn has_p2p_tp4_direct_rs_push4(&self) -> bool {
        self.fn_p2p_tp4_direct_rs_push4_fp16.is_some()
    }

    #[inline]
    pub fn has_p2p_hier_pix_node_ar(&self) -> bool {
        self.fn_p2p_hier_pix_node_ar_fp16.is_some()
    }

    #[inline]
    pub fn has_p2p_ar_postnorm_res_prenorm(&self) -> bool {
        self.fn_p2p_ar_postnorm_res_prenorm_fp16.is_some()
    }

    #[inline]
    pub fn has_qsa_indexer_causal(&self) -> bool {
        self.fn_qsa_indexer_causal_scores_fp16.is_some()
    }

    #[inline]
    pub fn has_fa2_d128_paged_prefill(&self) -> bool {
        self.fn_fa2_d128_paged_prefill_fp16.is_some()
    }

    #[inline]
    pub fn has_fa2_d128_decode(&self) -> bool {
        self.fn_fa2_d128_decode_fp16.is_some()
    }

    #[inline]
    pub fn has_fa2_d128(&self) -> bool {
        self.has_fa2_d128_paged_prefill() && self.has_fa2_d128_decode()
    }

    #[inline]
    pub fn has_nvfp4_embedding_lookup(&self) -> bool {
        self.fn_nvfp4_embedding_lookup_fp16.is_some()
    }

    #[inline]
    pub fn has_muse_qknorm_rope_kv_store(&self) -> bool {
        self.fn_muse_qknorm_rope_kv_store_fp16.is_some()
    }

    #[inline]
    pub fn has_muse_sigmoid_gate_mul_strided(&self) -> bool {
        self.fn_muse_sigmoid_gate_mul_strided_fp16.is_some()
    }

    #[inline]
    pub fn has_muse_postnorm_res_prenorm(&self) -> bool {
        self.fn_muse_postnorm_res_prenorm_fp16.is_some()
    }

    #[inline]
    pub fn has_softcap_logits(&self) -> bool {
        self.fn_softcap_logits_fp32.is_some()
    }

    /// True when the full Muse-Glimmer-1.5-30B-NVFP4 native SM75 kernel suite
    /// (FA2 D=128 prefill+decode, 4-in-1 P2P PostNorm+Res+PreNorm, NVFP4 embedding,
    /// QKNorm+RoPE+KV-store, strided sigmoid gate, single-GPU PostNorm+Res+PreNorm,
    /// and FP32 logit softcap) is exported by the loaded `.so`.
    #[inline]
    pub fn has_muse_ops(&self) -> bool {
        self.has_p2p_ar_postnorm_res_prenorm()
            && self.has_fa2_d128()
            && self.has_nvfp4_embedding_lookup()
            && self.has_muse_qknorm_rope_kv_store()
            && self.has_muse_sigmoid_gate_mul_strided()
            && self.has_muse_postnorm_res_prenorm()
            && self.has_softcap_logits()
    }

    #[inline]
    pub fn has_qsa_plan_direct_bq4_dcp2(&self) -> bool {
        self.fn_qsa_plan_direct_bq4_dcp2.is_some()
    }

    #[inline]
    pub fn has_qsa_flash_bq4_g8_bn32_ptx(&self) -> bool {
        self.fn_qsa_flash_bq4_g8_bn32_ptx.is_some()
    }

    #[inline]
    pub fn has_qsa_indexer_causal_smem_fp16out(&self) -> bool {
        self.fn_qsa_indexer_causal_smem_fp16out.is_some()
    }

    #[inline]
    pub fn has_qsa_topk512_2pass_sorted(&self) -> bool {
        self.fn_qsa_topk512_2pass_sorted.is_some()
    }

    #[inline]
    pub fn has_dcp2_a2a_lse_reduce_fp16_gated(&self) -> bool {
        self.fn_dcp2_a2a_lse_reduce_fp16_gated.is_some()
    }

    #[inline]
    pub fn has_gdn_conv1d_split_l2norm_fp16(&self) -> bool {
        self.fn_gdn_conv1d_split_l2norm_fp16.is_some()
    }

    #[inline]
    pub fn has_hc_stage1_norm_int8_inj_sm75(&self) -> bool {
        self.fn_hc_stage1_norm_int8_inj_sm75.is_some()
    }

    #[inline]
    pub fn has_hc_stage2_up_imma_gate_mix_sm75(&self) -> bool {
        self.fn_hc_stage2_up_imma_gate_mix_sm75.is_some()
    }

    #[inline]
    pub fn has_hc_prefill_imma(&self) -> bool {
        self.has_hc_stage1_norm_int8_inj_sm75() && self.has_hc_stage2_up_imma_gate_mix_sm75()
    }

    #[inline]
    pub fn has_moe_prefill_fused_sm75(&self) -> bool {
        self.fn_moe_prefill_fused_sm75.is_some()
    }

    #[inline]
    pub fn has_p2p_push_reducescatter4_fp16(&self) -> bool {
        self.fn_p2p_push_reducescatter4_fp16.is_some()
    }

    #[inline]
    pub fn has_p2p_push_allgather4_fp16(&self) -> bool {
        self.fn_p2p_push_allgather4_fp16.is_some()
    }

    #[inline]
    pub fn has_p2p_push_sp4(&self) -> bool {
        self.has_p2p_push_reducescatter4_fp16() && self.has_p2p_push_allgather4_fp16()
    }

    #[inline]
    pub fn has_dflash_sum_peer_fp16(&self) -> bool {
        self.fn_dflash_sum_peer_fp16.is_some()
    }

    #[inline]
    pub fn has_qsa_sparse_prefill_v0220(&self) -> bool {
        self.has_qsa_plan_direct_bq4_dcp2()
            && self.has_qsa_flash_bq4_g8_bn32_ptx()
            && self.has_qsa_indexer_causal_smem_fp16out()
            && self.has_qsa_topk512_2pass_sorted()
            && self.has_dcp2_a2a_lse_reduce_fp16_gated()
    }

    #[inline]
    pub fn has_moe_prefill_fused_int8_g128_sm75(&self) -> bool {
        self.fn_moe_prefill_fused_int8_g128_sm75.is_some()
    }

    #[inline]
    pub fn has_gdn_wy_prep_ap_2cta_sm75(&self) -> bool {
        self.fn_gdn_wy_prep_ap_2cta_sm75.is_some()
    }

    #[inline]
    pub fn has_gdn_wy_recurrent_o_2cta_sm75(&self) -> bool {
        self.fn_gdn_wy_recurrent_o_2cta_sm75.is_some()
    }

    #[inline]
    pub fn has_gdn_wy_2cta_prefill(&self) -> bool {
        self.has_gdn_wy_prep_ap_2cta_sm75() && self.has_gdn_wy_recurrent_o_2cta_sm75()
    }

    #[inline]
    pub fn has_dense_prefill_int8_g128_fp16out_sm75(&self) -> bool {
        self.fn_dense_prefill_int8_g128_fp16out_sm75.is_some()
    }

    #[inline]
    pub fn has_p2p_pair_reduce_fp16(&self) -> bool {
        self.fn_p2p_pair_reduce_fp16.is_some()
    }

    #[inline]
    pub fn has_p2p_pair_copy_fp16(&self) -> bool {
        self.fn_p2p_pair_copy_fp16.is_some()
    }

    #[inline]
    pub fn has_p2p_pair_ops(&self) -> bool {
        self.has_p2p_pair_reduce_fp16() && self.has_p2p_pair_copy_fp16()
    }

    #[inline]
    pub fn has_dcp2_pair_p2p_lse_fp16_gated(&self) -> bool {
        self.fn_dcp2_pair_p2p_lse_fp16_gated.is_some()
    }

    #[inline]
    pub fn has_qsa_plan_bq2_union_blocks(&self) -> bool {
        self.fn_qsa_plan_bq2_union_blocks.is_some()
    }

    #[inline]
    pub fn has_qsa_flash_bq2_g8_bn32_ptx(&self) -> bool {
        self.fn_qsa_flash_bq2_g8_bn32_ptx.is_some()
    }

    #[inline]
    pub fn has_qsa_sparse_bq2_prefill(&self) -> bool {
        self.has_qsa_plan_bq2_union_blocks() && self.has_qsa_flash_bq2_g8_bn32_ptx()
    }

    #[inline]
    pub fn has_moe_nvfp4_gateup_bm64_fp32_2cta(&self) -> bool {
        self.fn_moe_nvfp4_gateup_bm64_fp32_2cta.is_some()
    }

    #[inline]
    pub fn has_moe_nvfp4_prefill_2cta_fp32_sm75(&self) -> bool {
        self.fn_moe_nvfp4_prefill_2cta_fp32_sm75.is_some()
    }

    #[inline]
    pub fn has_hc_prefill_fp16(&self) -> bool {
        self.fn_hc_stage1_combine_norm_inj_fp16.is_some()
            && self.fn_hc_stage2a_down_hmma_fp16.is_some()
            && self.fn_hc_stage2_up_hmma_gate_mix_fp16.is_some()
    }

    #[inline]
    pub fn has_qsa_indexer_rev32k(&self) -> bool {
        self.fn_qsa_indexer_rev32k_workspace_bytes.is_some()
            && self.fn_qsa_indexer_rev32k_topk512_fp16.is_some()
    }

    #[inline]
    pub fn has_beta9_moe_gdn_strided(&self) -> bool {
        self.fn_topk_softmax_strided_fp16.is_some()
            && self.fn_silu_and_mul_gated_fp16.is_some()
            && self.fn_silu_mul_gated_to_int8_g128.is_some()
            && self.fn_gdn_conv1d_split_l2norm_strided_fp16.is_some()
            && self.fn_gdn_rmsnorm_sigmoid_gate_strided_fp16.is_some()
            && self.fn_gdn_fused_sigmoid_gating_strided_fp16.is_some()
    }

    #[inline]
    pub fn has_moe_nvfp4_2cta_split(&self) -> bool {
        self.fn_moe_nvfp4_prefill_2cta_fp32_gateup_sm75.is_some()
            && self.fn_moe_nvfp4_prefill_2cta_fp32_down_sm75.is_some()
    }

    #[inline]
    pub fn has_moe_prefill_fused_split(&self) -> bool {
        self.fn_moe_prefill_fused_gateup_sm75.is_some()
            && self.fn_moe_prefill_fused_down_sm75.is_some()
    }

    #[inline]
    pub fn has_moe_int8_g128_split(&self) -> bool {
        self.fn_moe_prefill_fused_int8_g128_gateup_sm75.is_some()
            && self.fn_moe_prefill_fused_int8_g128_down_sm75.is_some()
    }

    #[inline]
    pub fn has_moe_prefill_split(&self) -> bool {
        self.has_moe_nvfp4_2cta_split()
            && self.has_moe_prefill_fused_split()
            && self.has_moe_int8_g128_split()
    }

    #[inline]
    pub fn has_qsa_flash_bq4_headsplit(&self) -> bool {
        self.fn_qsa_flash_bq4_g8_bn32_headsplit_ptx.is_some()
    }

    #[inline]
    pub fn has_qsa_flash_bq2_headsplit(&self) -> bool {
        self.fn_qsa_flash_bq2_g8_bn32_headsplit_ptx.is_some()
    }

    #[inline]
    pub fn has_ar_quant_int8_g128(&self) -> bool {
        self.fn_ar_quant_fp16_to_int8_g128.is_some()
            && self.fn_ar_dequant_int8_g128_to_fp16.is_some()
    }

    #[inline]
    pub fn has_p2p_pair_reduce_int8_g128(&self) -> bool {
        self.fn_p2p_pair_reduce_int8_g128_to_int8_g128.is_some()
            && self.fn_p2p_pair_reduce_int8_g128_to_fp16.is_some()
    }

    #[inline]
    pub fn has_p2p_push_sp4_int8_g128(&self) -> bool {
        self.fn_p2p_push_reducescatter4_int8_g128.is_some()
            && self.fn_p2p_push_allgather4_int8_g128.is_some()
    }

    #[inline]
    pub fn has_p2p_int8_ar_all(&self) -> bool {
        self.has_ar_quant_int8_g128()
            && self.has_p2p_pair_reduce_int8_g128()
            && self.has_p2p_push_sp4_int8_g128()
    }

    #[inline]
    pub fn has_qsa_pool2_int8_soa(&self) -> bool {
        self.fn_qsa_compress_store_int8_soa.is_some()
            && self.fn_qsa_scorer_dp4a_int8_soa.is_some()
            && self.fn_qsa_dequant_pool2_int8_soa_to_fp16.is_some()
    }

    #[inline]
    pub fn has_qsa_indexer_rev32k_int8_soa(&self) -> bool {
        self.fn_qsa_indexer_rev32k_int8_soa_sm75.is_some()
            && self.fn_qsa_indexer_rev32k_workspace_bytes.is_some()
    }

    #[inline]
    pub fn has_qsa_int8_indexer_all(&self) -> bool {
        self.has_qsa_pool2_int8_soa() && self.has_qsa_indexer_rev32k_int8_soa()
    }

    #[inline]
    pub fn has_hc_stage2a_down_imma_silu_sm75(&self) -> bool {
        self.fn_hc_stage2a_down_imma_silu_sm75.is_some()
    }

    #[inline]
    pub fn has_hc_prefill_imma_full(&self) -> bool {
        self.has_hc_prefill_imma() && self.has_hc_stage2a_down_imma_silu_sm75()
    }

    /// Contract C-001.1: 100% lossless FP16 Direct UVA balanced FP32 ReduceScatter + Push4 AllGather.
    ///
    /// # Safety
    /// `peer_ptrs` must point to `world_size` valid UVA FP16 staging buffers (host or device array);
    /// `local_buf`, `scratch_fp16`, and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_tp4_direct_rs_push4_fp16(
        &self,
        peer_ptrs: *const *mut c_void,
        local_buf: *mut c_void,
        scratch_fp16: *mut c_void,
        rank: i32,
        world_size: i32,
        num_elems: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_tp4_direct_rs_push4_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_tp4_direct_rs_push4_fp16",
            })?;
        check_status(
            f(
                peer_ptrs,
                local_buf,
                scratch_fp16,
                rank,
                world_size,
                num_elems,
                stream,
            ),
            "sm75_p2p_tp4_direct_rs_push4_fp16",
        )
    }

    /// Contract C-001.2: 100% lossless FP16 2-level PIX + 1-hop NODE hierarchical AllReduce.
    ///
    /// # Safety
    /// `peer_ptrs` must point to `world_size` valid UVA FP16 staging buffers (host array recommended
    /// for cross-RC CE-DMA; device array also supported); `local_buf`, `stage_buf`, and `stream`
    /// must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_hier_pix_node_ar_fp16(
        &self,
        peer_ptrs: *const *mut c_void,
        local_buf: *mut c_void,
        stage_buf: *mut c_void,
        rank: i32,
        world_size: i32,
        intra_group_size: i32,
        num_elems: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_hier_pix_node_ar_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_hier_pix_node_ar_fp16",
            })?;
        check_status(
            f(
                peer_ptrs,
                local_buf,
                stage_buf,
                rank,
                world_size,
                intra_group_size,
                num_elems,
                stream,
            ),
            "sm75_p2p_hier_pix_node_ar_fp16",
        )
    }

    /// Contract C-001.3: Muse-Glimmer CUDA-Graph-safe 4-in-1 fused P2P AR + PostNorm + ResAdd + optional PreNorm.
    ///
    /// # Safety
    /// All pointers (`peer_ptrs`, device tensors, optional `pre_w_fp32_or_null`/`pre_out_or_null`)
    /// and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_ar_postnorm_res_prenorm_fp16(
        &self,
        peer_ptrs: *const *mut c_void,
        partial_in: *const c_void,
        residual_inout: *mut c_void,
        post_w_fp32: *const c_void,
        pre_w_fp32_or_null: *const c_void,
        pre_out_or_null: *mut c_void,
        rank: i32,
        world_size: i32,
        rows: i32,
        hidden_size: i32,
        post_eps: f32,
        pre_eps: f32,
        add_one_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_ar_postnorm_res_prenorm_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_ar_postnorm_res_prenorm_fp16",
            })?;
        check_status(
            f(
                peer_ptrs,
                partial_in,
                residual_inout,
                post_w_fp32,
                pre_w_fp32_or_null,
                pre_out_or_null,
                rank,
                world_size,
                rows,
                hidden_size,
                post_eps,
                pre_eps,
                add_one_offset,
                stream,
            ),
            "sm75_p2p_ar_postnorm_res_prenorm_fp16",
        )
    }

    /// Contract C-002: QSA causal lower-triangular indexer scorer
    /// (`compress_ratio <= 1`: `k_pos <= q_start_pos + qi`; `compress_ratio > 1`:
    /// `k_pos <= (q_start_pos + qi) / compress_ratio`, `-inf` above).
    ///
    /// # Safety
    /// All device pointers (`weights` may be null for 1.0) and `stream` must be valid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_indexer_causal_scores_fp16(
        &self,
        q_idx: *const c_void,
        k_idx: *const c_void,
        weights: *const f32,
        scores_out: *mut f32,
        num_q: i32,
        num_k: i32,
        head_dim: i32,
        num_heads: i32,
        q_start_pos: i32,
        compress_ratio: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_indexer_causal_scores_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_indexer_causal_scores_fp16",
            })?;
        check_status(
            f(
                q_idx,
                k_idx,
                weights,
                scores_out,
                num_q,
                num_k,
                head_dim,
                num_heads,
                q_start_pos,
                compress_ratio,
                stream,
            ),
            "sm75_qsa_indexer_causal_scores_fp16",
        )
    }

    /// Contract C-003.1: Native SM75 `mma.sync.m16n8k8` FlashAttention-2 Prefill (`head_dim=128`).
    ///
    /// # Safety
    /// All device pointers (`q_cu_seqlens`, `lse_opt`, and `block_table` for SWA ring may be null)
    /// and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fa2_d128_paged_prefill_fp16(
        &self,
        q: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        block_table: *const i32,
        seq_lens: *const i32,
        q_cu_seqlens: *const i32,
        out: *mut c_void,
        lse_opt: *mut f32,
        num_seqs: i32,
        max_q_len: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        page_size: i32,
        max_blocks_per_seq: i32,
        window_left: i32,
        kv_dtype: i32,
        is_swa_ring: i32,
        swa_ring_cap: i32,
        softmax_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_fa2_d128_paged_prefill_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_fa2_d128_paged_prefill_fp16",
            })?;
        check_status(
            f(
                q,
                k_cache,
                v_cache,
                block_table,
                seq_lens,
                q_cu_seqlens,
                out,
                lse_opt,
                num_seqs,
                max_q_len,
                num_q_heads,
                num_kv_heads,
                page_size,
                max_blocks_per_seq,
                window_left,
                kv_dtype,
                is_swa_ring,
                swa_ring_cap,
                softmax_scale,
                stream,
            ),
            "sm75_fa2_d128_paged_prefill_fp16",
        )
    }

    /// Contract C-003.2: Native SM75 CUDA-Graph-safe Split-KV Decode (`head_dim=128`).
    ///
    /// # Safety
    /// All device pointers (`lse_opt`, `split_scratch`, and `block_table` for SWA ring may be null)
    /// and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fa2_d128_decode_fp16(
        &self,
        q: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        block_table: *const i32,
        seq_lens: *const i32,
        out: *mut c_void,
        lse_opt: *mut f32,
        split_scratch: *mut c_void,
        num_seqs: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        page_size: i32,
        max_blocks_per_seq: i32,
        window_left: i32,
        kv_dtype: i32,
        is_swa_ring: i32,
        swa_ring_cap: i32,
        softmax_scale: f32,
        max_splits: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_fa2_d128_decode_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_fa2_d128_decode_fp16",
            })?;
        check_status(
            f(
                q,
                k_cache,
                v_cache,
                block_table,
                seq_lens,
                out,
                lse_opt,
                split_scratch,
                num_seqs,
                num_q_heads,
                num_kv_heads,
                page_size,
                max_blocks_per_seq,
                window_left,
                kv_dtype,
                is_swa_ring,
                swa_ring_cap,
                softmax_scale,
                max_splits,
                stream,
            ),
            "sm75_fa2_d128_decode_fp16",
        )
    }

    /// Contract C-003.3: ModelOpt NVFP4 embedding lookup (+ optional fused unit RMSNorm).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_embedding_lookup_fp16(
        &self,
        token_ids: *const i32,
        w_packed: *const c_void,
        w_scale_fp8: *const c_void,
        w_scale2: f32,
        out_fp16: *mut c_void,
        num_tokens: i32,
        hidden_size: i32,
        apply_unit_rmsnorm: i32,
        rms_eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_nvfp4_embedding_lookup_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_nvfp4_embedding_lookup_fp16",
            })?;
        check_status(
            f(
                token_ids,
                w_packed,
                w_scale_fp8,
                w_scale2,
                out_fp16,
                num_tokens,
                hidden_size,
                apply_unit_rmsnorm,
                rms_eps,
                stream,
            ),
            "sm75_nvfp4_embedding_lookup_fp16",
        )
    }

    /// Contract C-003.4: Muse-Glimmer fused parameterless QK-Norm (`qk_scale_factor`) + RoPE/NoPE + KV store.
    ///
    /// # Safety
    /// All device pointers (`slot_indices` for SWA ring and `k_cache`/`v_cache` may be null if unused)
    /// and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn muse_qknorm_rope_kv_store_fp16(
        &self,
        qkv_gate_buf: *mut c_void,
        qkv_gate_stride: i32,
        positions: *const i32,
        slot_indices: *const i32,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        num_tokens: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        qk_scale_factor: f32,
        rope_theta: f32,
        apply_rope: i32,
        rms_eps: f32,
        kv_dtype: i32,
        is_swa_ring: i32,
        swa_ring_cap: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_muse_qknorm_rope_kv_store_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_muse_qknorm_rope_kv_store_fp16",
            })?;
        check_status(
            f(
                qkv_gate_buf,
                qkv_gate_stride,
                positions,
                slot_indices,
                k_cache,
                v_cache,
                num_tokens,
                num_q_heads,
                num_kv_heads,
                head_dim,
                qk_scale_factor,
                rope_theta,
                apply_rope,
                rms_eps,
                kv_dtype,
                is_swa_ring,
                swa_ring_cap,
                stream,
            ),
            "sm75_muse_qknorm_rope_kv_store_fp16",
        )
    }

    /// Contract C-003.5: Muse-Glimmer strided in-place sigmoid attention gate (`attn_out *= sigmoid(gate)`).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn muse_sigmoid_gate_mul_strided_fp16(
        &self,
        attn_out: *mut c_void,
        qkv_gate_buf: *const c_void,
        rows: i32,
        cols: i32,
        gate_stride: i32,
        gate_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_muse_sigmoid_gate_mul_strided_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_muse_sigmoid_gate_mul_strided_fp16",
            })?;
        check_status(
            f(
                attn_out,
                qkv_gate_buf,
                rows,
                cols,
                gate_stride,
                gate_offset,
                stream,
            ),
            "sm75_muse_sigmoid_gate_mul_strided_fp16",
        )
    }

    /// Contract C-003.6: Muse-Glimmer single-GPU fused PostNorm + ResAdd + optional PreNorm (FP32 weights).
    ///
    /// # Safety
    /// All device pointers (optional `pre_w_fp32_or_null`/`pre_out_or_null` may be null)
    /// and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn muse_postnorm_res_prenorm_fp16(
        &self,
        proj_in: *const c_void,
        residual_inout: *mut c_void,
        post_w_fp32: *const c_void,
        pre_w_fp32_or_null: *const c_void,
        pre_out_or_null: *mut c_void,
        rows: i32,
        hidden_size: i32,
        post_eps: f32,
        pre_eps: f32,
        add_one_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_muse_postnorm_res_prenorm_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_muse_postnorm_res_prenorm_fp16",
            })?;
        check_status(
            f(
                proj_in,
                residual_inout,
                post_w_fp32,
                pre_w_fp32_or_null,
                pre_out_or_null,
                rows,
                hidden_size,
                post_eps,
                pre_eps,
                add_one_offset,
                stream,
            ),
            "sm75_muse_postnorm_res_prenorm_fp16",
        )
    }

    /// Contract C-003.7: In-place FP32 logit multiplier + tanh softcap.
    ///
    /// # Safety
    /// `logits` and `stream` must be valid for the active CUDA context.
    pub unsafe fn softcap_logits_fp32(
        &self,
        logits: *mut f32,
        num_elems: i64,
        output_multiplier: f32,
        softcap: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_softcap_logits_fp32
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_softcap_logits_fp32",
            })?;
        check_status(
            f(logits, num_elems, output_multiplier, softcap, stream),
            "sm75_softcap_logits_fp32",
        )
    }

    /* ===================================================================== */
    /* 13. v0.2.2.0 (Contracts C-101 & C-102): QSA/GDN/HC-IMMA/MoE/P2P Push4 */
    /* ===================================================================== */

    /// Contract C-101.1: QSA BQ=4 direct union plan builder for DCP2 sparse prefill.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_plan_direct_bq4_dcp2(
        &self,
        sorted_block_indices: *const i32,
        query_positions: *const i32,
        num_queries: i32,
        top_k_blocks: i32,
        dcp_rank: i32,
        plan_blocks: *mut i32,
        plan_masks8: *mut u8,
        plan_counts: *mut i32,
        max_union_blocks: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_plan_direct_bq4_dcp2
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_plan_direct_bq4_dcp2",
            })?;
        check_status(
            f(
                sorted_block_indices,
                query_positions,
                num_queries,
                top_k_blocks,
                dcp_rank,
                plan_blocks,
                plan_masks8,
                plan_counts,
                max_union_blocks,
                stream,
            ),
            "sm75_qsa_plan_direct_bq4_dcp2",
        )
    }

    /// Contract C-101.2: QSA BQ=4 G=8 BN=32 native SM75 PTX sparse flash prefill.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_flash_bq4_g8_bn32_ptx(
        &self,
        q_fp16: *const c_void,
        k_cache_fp8: *const c_void,
        v_cache_fp8: *const c_void,
        k_scales: *const f32,
        v_scales: *const f32,
        block_table: *const i32,
        plan_blocks: *const i32,
        plan_masks8: *const u8,
        plan_counts: *const i32,
        local_o_fp16: *mut c_void,
        local_lse_f32_2: *mut f32,
        num_queries: i32,
        num_q_heads: i32,
        page_size: i32,
        max_blocks_per_seq: i32,
        max_union_blocks: i32,
        group_offset: i32,
        group_count: i32,
        softmax_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_flash_bq4_g8_bn32_ptx
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_flash_bq4_g8_bn32_ptx",
            })?;
        check_status(
            f(
                q_fp16,
                k_cache_fp8,
                v_cache_fp8,
                k_scales,
                v_scales,
                block_table,
                plan_blocks,
                plan_masks8,
                plan_counts,
                local_o_fp16,
                local_lse_f32_2,
                num_queries,
                num_q_heads,
                page_size,
                max_blocks_per_seq,
                max_union_blocks,
                group_offset,
                group_count,
                softmax_scale,
                stream,
            ),
            "sm75_qsa_flash_bq4_g8_bn32_ptx",
        )
    }

    /// Contract C-101.3: QSA causal SMEM indexer emitting order-preserving 15-bit u16 scores.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_indexer_causal_smem_fp16out(
        &self,
        q_idx_fp16: *const c_void,
        k_idx_cache: *const c_void,
        block_table: *const i32,
        head_weights_fp32: *const f32,
        scores_ord15_u16: *mut u16,
        row_start: i32,
        num_rows: i32,
        seq_start_pos: i32,
        total_vis_blocks: i32,
        page_size: i32,
        kv_dtype: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_indexer_causal_smem_fp16out
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_indexer_causal_smem_fp16out",
            })?;
        check_status(
            f(
                q_idx_fp16,
                k_idx_cache,
                block_table,
                head_weights_fp32,
                scores_ord15_u16,
                row_start,
                num_rows,
                seq_start_pos,
                total_vis_blocks,
                page_size,
                kv_dtype,
                stream,
            ),
            "sm75_qsa_indexer_causal_smem_fp16out",
        )
    }

    /// Contract C-101.4: QSA 2-pass sorted TopK-512 over ord15 u16 indexer scores.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_topk512_2pass_sorted(
        &self,
        scores_ord15_u16: *const u16,
        vis_block_counts: *const i32,
        out_sorted_blocks: *mut i32,
        num_rows: i32,
        score_stride: i32,
        k_select: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_topk512_2pass_sorted
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_topk512_2pass_sorted",
            })?;
        check_status(
            f(
                scores_ord15_u16,
                vis_block_counts,
                out_sorted_blocks,
                num_rows,
                score_stride,
                k_select,
                stream,
            ),
            "sm75_qsa_topk512_2pass_sorted",
        )
    }

    /// Contract C-101.5: Lossless DCP2 A2A LSE reduction with fused sigmoid gate.
    ///
    /// # Safety
    /// All device/UVA pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dcp2_a2a_lse_reduce_fp16_gated(
        &self,
        peer_o_fp16: *const *mut c_void,
        peer_lse_f32_2: *const *mut f32,
        gate_fp16: *const c_void,
        out_fp16: *mut c_void,
        dcp_rank: i32,
        num_queries: i32,
        num_q_heads: i32,
        head_dim: i32,
        group_offset: i32,
        group_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dcp2_a2a_lse_reduce_fp16_gated
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dcp2_a2a_lse_reduce_fp16_gated",
            })?;
        check_status(
            f(
                peer_o_fp16,
                peer_lse_f32_2,
                gate_fp16,
                out_fp16,
                dcp_rank,
                num_queries,
                num_q_heads,
                head_dim,
                group_offset,
                group_count,
                stream,
            ),
            "sm75_dcp2_a2a_lse_reduce_fp16_gated",
        )
    }

    /// Contract C-101.6: Fused GDN causal Conv1D + split Q/K/V + L2-norm.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_conv1d_split_l2norm_fp16(
        &self,
        x_qkv_fp16: *const c_void,
        conv_w_fp16: *const c_void,
        conv_b_fp16: *const c_void,
        conv_state_fp16: *mut c_void,
        cu_seqlens: *const i32,
        state_indices: *const i32,
        out_q_fp16: *mut c_void,
        out_k_fp16: *mut c_void,
        out_v_fp16: *mut c_void,
        num_seqs: i32,
        total_tokens: i32,
        q_heads: i32,
        v_heads: i32,
        head_dim: i32,
        kernel_size: i32,
        l2_eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_conv1d_split_l2norm_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_conv1d_split_l2norm_fp16",
            })?;
        check_status(
            f(
                x_qkv_fp16,
                conv_w_fp16,
                conv_b_fp16,
                conv_state_fp16,
                cu_seqlens,
                state_indices,
                out_q_fp16,
                out_k_fp16,
                out_v_fp16,
                num_seqs,
                total_tokens,
                q_heads,
                v_heads,
                head_dim,
                kernel_size,
                l2_eps,
                stream,
            ),
            "sm75_gdn_conv1d_split_l2norm_fp16",
        )
    }

    /// Contract C-102.1a: Fused HC Stage 1 (combine + RMSNorm + INT8-g128 + rrms + w_inj).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_stage1_norm_int8_inj_sm75(
        &self,
        hc_streams_fp16: *mut c_void,
        block_out_fp16: *const c_void,
        norm_w_fp32: *const c_void,
        w_inj_fp16: *const c_void,
        out_q_int8: *mut i8,
        out_s_fp32: *mut f32,
        out_rrms_fp32: *mut f32,
        out_inj_fp16: *mut c_void,
        rows: i32,
        hidden_dim: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_hc_stage1_norm_int8_inj_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_hc_stage1_norm_int8_inj_sm75",
            })?;
        check_status(
            f(
                hc_streams_fp16,
                block_out_fp16,
                norm_w_fp32,
                w_inj_fp16,
                out_q_int8,
                out_s_fp32,
                out_rrms_fp32,
                out_inj_fp16,
                rows,
                hidden_dim,
                eps,
                stream,
            ),
            "sm75_hc_stage1_norm_int8_inj_sm75",
        )
    }

    /// Contract C-102.1b: Fused HC Stage 2 (SM75 INT8 IMMA `m8n8k16` w_up + factored hc_gate_mix).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_stage2_up_imma_gate_mix_sm75(
        &self,
        down_q_int8: *const i8,
        down_s_fp32: *const f32,
        w_up_int8: *const i8,
        w_up_s_fp32: *const f32,
        hc_streams_fp16: *const c_void,
        rrms_fp32: *const f32,
        norm_w_fp32: *const c_void,
        inj_fp16: *const c_void,
        out_block_in_fp16: *mut c_void,
        rows: i32,
        hidden_dim: i32,
        bottleneck_dim: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_hc_stage2_up_imma_gate_mix_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_hc_stage2_up_imma_gate_mix_sm75",
            })?;
        check_status(
            f(
                down_q_int8,
                down_s_fp32,
                w_up_int8,
                w_up_s_fp32,
                hc_streams_fp16,
                rrms_fp32,
                norm_w_fp32,
                inj_fp16,
                out_block_in_fp16,
                rows,
                hidden_dim,
                bottleneck_dim,
                stream,
            ),
            "sm75_hc_stage2_up_imma_gate_mix_sm75",
        )
    }

    /// Contract C-102.2: 3-stage fused SM75 prefill MoE (NVFP4 & FP8 block-128, FP32/FP16 accum).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_prefill_fused_sm75(
        &self,
        x_fp16: *const c_void,
        topk_ids: *const i32,
        topk_weights: *const f32,
        w13_packed: *const c_void,
        w13_scales: *const c_void,
        w13_gscales: *const f32,
        w2_packed: *const c_void,
        w2_scales: *const c_void,
        w2_gscales: *const f32,
        out_with_shared_fp16: *mut c_void,
        workspace: *mut c_void,
        ws_bytes: usize,
        num_tokens: i32,
        hidden_size: i32,
        inter_size: i32,
        num_experts_local: i32,
        expert_offset: i32,
        top_k: i32,
        quant_kind: i32,
        accum_mode: i32,
        down_band_n_tiles: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_prefill_fused_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_prefill_fused_sm75",
            })?;
        check_status(
            f(
                x_fp16,
                topk_ids,
                topk_weights,
                w13_packed,
                w13_scales,
                w13_gscales,
                w2_packed,
                w2_scales,
                w2_gscales,
                out_with_shared_fp16,
                workspace,
                ws_bytes,
                num_tokens,
                hidden_size,
                inter_size,
                num_experts_local,
                expert_offset,
                top_k,
                quant_kind,
                accum_mode,
                down_band_n_tiles,
                stream,
            ),
            "sm75_moe_prefill_fused_sm75",
        )
    }

    /// Contract C-102.4a: 100% lossless FP16+FP32 PIX P2P Push4 ReduceScatter.
    ///
    /// # Safety
    /// All device/UVA pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_push_reducescatter4_fp16(
        &self,
        peer_stage_ptrs: *const *mut c_void,
        local_in_fp16: *const c_void,
        local_shard_out_fp16: *mut c_void,
        peer_signal_ptrs: *const *mut u32,
        local_signal_ptr: *mut u32,
        step_seq: u32,
        rank: i32,
        world_size: i32,
        total_elems: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_push_reducescatter4_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_push_reducescatter4_fp16",
            })?;
        check_status(
            f(
                peer_stage_ptrs,
                local_in_fp16,
                local_shard_out_fp16,
                peer_signal_ptrs,
                local_signal_ptr,
                step_seq,
                rank,
                world_size,
                total_elems,
                stream,
            ),
            "sm75_p2p_push_reducescatter4_fp16",
        )
    }

    /// Contract C-102.4b: 100% lossless FP16 PIX P2P Push4 AllGather.
    ///
    /// # Safety
    /// All device/UVA pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_push_allgather4_fp16(
        &self,
        peer_out_ptrs: *const *mut c_void,
        local_shard_in_fp16: *const c_void,
        local_out_fp16: *mut c_void,
        peer_signal_ptrs: *const *mut u32,
        local_signal_ptr: *mut u32,
        step_seq: u32,
        rank: i32,
        world_size: i32,
        shard_elems: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_push_allgather4_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_push_allgather4_fp16",
            })?;
        check_status(
            f(
                peer_out_ptrs,
                local_shard_in_fp16,
                local_out_fp16,
                peer_signal_ptrs,
                local_signal_ptr,
                step_seq,
                rank,
                world_size,
                shard_elems,
                stream,
            ),
            "sm75_p2p_push_allgather4_fp16",
        )
    }

    /// Contract C-102.5: 100% lossless 16B vectorized FP16+FP32 peer sum for DFlash.
    ///
    /// # Safety
    /// All device/UVA pointers and `stream` must be valid for the active CUDA context.
    pub unsafe fn dflash_sum_peer_fp16(
        &self,
        peer_ptrs: *const *const c_void,
        out_fp16: *mut c_void,
        num_peers: i32,
        num_elems: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_dflash_sum_peer_fp16.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_dflash_sum_peer_fp16",
        })?;
        check_status(
            f(peer_ptrs, out_fp16, num_peers, num_elems, stream),
            "sm75_dflash_sum_peer_fp16",
        )
    }

    /* ===================================================================== */
    /* 14. v0.2.1-beta3 (Contracts C-201 & C-202):                           */
    /*     INT8-g128 Fused MoE & Dense Prefill, GDN 2-CTA/SM, Pair P2P/DCP2  */
    /* ===================================================================== */

    /// Contract C-201.1: 3-stage fused SM75 prefill MoE directly consuming `Int8Group128` weights.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_prefill_fused_int8_g128_sm75(
        &self,
        x_fp16: *const c_void,
        topk_ids: *const i32,
        topk_weights: *const f32,
        w13_int8: *const i8,
        w13_scales_f32: *const f32,
        w2_int8: *const i8,
        w2_scales_f32: *const f32,
        out_with_shared_fp16: *mut c_void,
        workspace: *mut c_void,
        ws_bytes: usize,
        num_tokens: i32,
        hidden_size: i32,
        inter_size: i32,
        num_experts_local: i32,
        expert_offset: i32,
        top_k: i32,
        accum_mode: i32,
        down_band_n_tiles: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_prefill_fused_int8_g128_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_prefill_fused_int8_g128_sm75",
            })?;
        check_status(
            f(
                x_fp16,
                topk_ids,
                topk_weights,
                w13_int8,
                w13_scales_f32,
                w2_int8,
                w2_scales_f32,
                out_with_shared_fp16,
                workspace,
                ws_bytes,
                num_tokens,
                hidden_size,
                inter_size,
                num_experts_local,
                expert_offset,
                top_k,
                accum_mode,
                down_band_n_tiles,
                stream,
            ),
            "sm75_moe_prefill_fused_int8_g128_sm75",
        )
    }

    /// Contract C-201.2a: GDN 2-CTA/SM fused WY `A_bar` & `P` preparation (`SMEM <= 28 KiB`).
    ///
    /// # Safety
    /// All device pointers (optional pointers may be null per C-ABI contract) and `stream`
    /// must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_wy_prep_ap_2cta_sm75(
        &self,
        q: *const c_void,
        k: *const c_void,
        beta: *const f32,
        g_in: *const f32,
        g_cumsum_out: *mut f32,
        a_bar_out: *mut c_void,
        p_out: *mut c_void,
        cu_seqlens: *const i32,
        chunk_indices: *const i32,
        total_tokens: i32,
        num_seqs: i32,
        nt_total: i32,
        h: i32,
        hg: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_wy_prep_ap_2cta_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_wy_prep_ap_2cta_sm75",
            })?;
        check_status(
            f(
                q,
                k,
                beta,
                g_in,
                g_cumsum_out,
                a_bar_out,
                p_out,
                cu_seqlens,
                chunk_indices,
                total_tokens,
                num_seqs,
                nt_total,
                h,
                hg,
                stream,
            ),
            "sm75_gdn_wy_prep_ap_2cta_sm75",
        )
    }

    /// Contract C-201.2b: GDN 2-CTA/SM fused WY recurrence + output (`KD=64, BV=16, SMEM <= 28 KiB`).
    ///
    /// # Safety
    /// All device pointers (optional pointers may be null per C-ABI contract) and `stream`
    /// must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_wy_recurrent_o_2cta_sm75(
        &self,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        a_bar: *const c_void,
        p_mat: *const c_void,
        g_cumsum: *const f32,
        h_state_in: *const f32,
        out: *mut c_void,
        h_state_out: *mut f32,
        cu_seqlens: *const i32,
        state_indices: *const i32,
        ckpt_state: *mut f32,
        ckpt_offsets: *const i32,
        state_stride_seq: i64,
        scale: f32,
        total_tokens: i32,
        num_seqs: i32,
        h: i32,
        hg: i32,
        v_dim: i32,
        bv_hint: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_wy_recurrent_o_2cta_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_wy_recurrent_o_2cta_sm75",
            })?;
        check_status(
            f(
                q,
                k,
                v,
                a_bar,
                p_mat,
                g_cumsum,
                h_state_in,
                out,
                h_state_out,
                cu_seqlens,
                state_indices,
                ckpt_state,
                ckpt_offsets,
                state_stride_seq,
                scale,
                total_tokens,
                num_seqs,
                h,
                hg,
                v_dim,
                bv_hint,
                stream,
            ),
            "sm75_gdn_wy_recurrent_o_2cta_sm75",
        )
    }

    /// Contract C-201.3: Fused SM75 dense prefill INT8-g128 -> FP16 GEMM (zero `d_c_i32` HBM bounce).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dense_prefill_int8_g128_fp16out_sm75(
        &self,
        x_fp16: *const c_void,
        w_int8: *const i8,
        w_scales_f32: *const f32,
        out_fp16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        accum_mode: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dense_prefill_int8_g128_fp16out_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dense_prefill_int8_g128_fp16out_sm75",
            })?;
        check_status(
            f(
                x_fp16,
                w_int8,
                w_scales_f32,
                out_fp16,
                m,
                n,
                k,
                accum_mode,
                stream,
            ),
            "sm75_dense_prefill_int8_g128_fp16out_sm75",
        )
    }

    /// Contract C-202.1: 100% lossless FP16+FP32 pairwise P2P/local reduce (`local_dst += peer_src`).
    ///
    /// # Safety
    /// All device/UVA pointers and `stream` must be valid for the active CUDA context.
    pub unsafe fn p2p_pair_reduce_fp16(
        &self,
        local_dst_fp16: *mut c_void,
        peer_src_fp16: *const c_void,
        count: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_pair_reduce_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_pair_reduce_fp16",
            })?;
        check_status(
            f(local_dst_fp16, peer_src_fp16, count, stream),
            "sm75_p2p_pair_reduce_fp16",
        )
    }

    /// Contract C-202.2: 100% lossless FP16 pairwise P2P copy (`peer_dst = local_src`).
    ///
    /// # Safety
    /// All device/UVA pointers and `stream` must be valid for the active CUDA context.
    pub unsafe fn p2p_pair_copy_fp16(
        &self,
        peer_dst_fp16: *mut c_void,
        local_src_fp16: *const c_void,
        count: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_pair_copy_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_pair_copy_fp16",
            })?;
        check_status(
            f(peer_dst_fp16, local_src_fp16, count, stream),
            "sm75_p2p_pair_copy_fp16",
        )
    }

    /// Contract C-202.3: 100% lossless pairwise DCP2 P2P/CE-DMA FP16 LSE reduce + fused sigmoid gate.
    ///
    /// # Safety
    /// All device/UVA pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dcp2_pair_p2p_lse_fp16_gated(
        &self,
        local_o_fp16: *const c_void,
        local_lse_f32_2: *const f32,
        peer_o_fp16: *const c_void,
        peer_lse_f32_2: *const f32,
        gate_fp16: *const c_void,
        out_fp16: *mut c_void,
        num_queries: i32,
        num_q_heads: i32,
        head_dim: i32,
        group_offset: i32,
        group_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dcp2_pair_p2p_lse_fp16_gated
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dcp2_pair_p2p_lse_fp16_gated",
            })?;
        check_status(
            f(
                local_o_fp16,
                local_lse_f32_2,
                peer_o_fp16,
                peer_lse_f32_2,
                gate_fp16,
                out_fp16,
                num_queries,
                num_q_heads,
                head_dim,
                group_offset,
                group_count,
                stream,
            ),
            "sm75_dcp2_pair_p2p_lse_fp16_gated",
        )
    }

    /* ===================================================================== */
    /* 15. v0.2.1 (Contract C-403): QSA Bq=2 & 2-CTA/SM FP32_EXACT NVFP4 MoE */
    /* ===================================================================== */

    /// Contract C-403.1a: QSA Bq=2 union block planner (2 consecutive queries per union plan).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_plan_bq2_union_blocks(
        &self,
        sorted_block_indices: *const i32,
        query_positions: *const i32,
        num_queries: i32,
        top_k_blocks: i32,
        dcp_rank: i32,
        plan_blocks: *mut i32,
        plan_masks8: *mut u8,
        plan_counts: *mut i32,
        max_union_blocks: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_plan_bq2_union_blocks
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_plan_bq2_union_blocks",
            })?;
        check_status(
            f(
                sorted_block_indices,
                query_positions,
                num_queries,
                top_k_blocks,
                dcp_rank,
                plan_blocks,
                plan_masks8,
                plan_counts,
                max_union_blocks,
                stream,
            ),
            "sm75_qsa_plan_bq2_union_blocks",
        )
    }

    /// Contract C-403.1b: QSA Bq=2 G=8 BN=32 native SM75 PTX sparse flash prefill (exact FP32 LSE).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_flash_bq2_g8_bn32_ptx(
        &self,
        q_fp16: *const c_void,
        k_cache_fp8: *const c_void,
        v_cache_fp8: *const c_void,
        k_scales: *const f32,
        v_scales: *const f32,
        block_table: *const i32,
        plan_blocks: *const i32,
        plan_masks8: *const u8,
        plan_counts: *const i32,
        local_o_fp16: *mut c_void,
        local_lse_f32_2: *mut f32,
        num_queries: i32,
        num_q_heads: i32,
        page_size: i32,
        max_blocks_per_seq: i32,
        max_union_blocks: i32,
        group_offset: i32,
        group_count: i32,
        softmax_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_flash_bq2_g8_bn32_ptx
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_flash_bq2_g8_bn32_ptx",
            })?;
        check_status(
            f(
                q_fp16,
                k_cache_fp8,
                v_cache_fp8,
                k_scales,
                v_scales,
                block_table,
                plan_blocks,
                plan_masks8,
                plan_counts,
                local_o_fp16,
                local_lse_f32_2,
                num_queries,
                num_q_heads,
                page_size,
                max_blocks_per_seq,
                max_union_blocks,
                group_offset,
                group_count,
                softmax_scale,
                stream,
            ),
            "sm75_qsa_flash_bq2_g8_bn32_ptx",
        )
    }

    /// Contract C-403.2a: Standalone 2-CTA/SM lossless FP32_EXACT NVFP4 GateUp+SwiGLU (BM=64).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_nvfp4_gateup_bm64_fp32_2cta(
        &self,
        x_fp16: *const c_void,
        w13_packed: *const c_void,
        w13_scales: *const c_void,
        w13_gscales: *const f32,
        out_act_sorted_fp16: *mut c_void,
        sorted_tasks: *const i32,
        tile_experts_64: *const i32,
        tile_starts_64: *const i32,
        tile_lens_64: *const i32,
        num_tiles_64_ptr: *const i32,
        work_counter: *mut i32,
        hidden_size: i32,
        inter_size: i32,
        top_k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_nvfp4_gateup_bm64_fp32_2cta
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_nvfp4_gateup_bm64_fp32_2cta",
            })?;
        check_status(
            f(
                x_fp16,
                w13_packed,
                w13_scales,
                w13_gscales,
                out_act_sorted_fp16,
                sorted_tasks,
                tile_experts_64,
                tile_starts_64,
                tile_lens_64,
                num_tiles_64_ptr,
                work_counter,
                hidden_size,
                inter_size,
                top_k,
                stream,
            ),
            "sm75_moe_nvfp4_gateup_bm64_fp32_2cta",
        )
    }

    /// Contract C-403.2b: Drop-in 3-stage 2-CTA/SM lossless FP32_EXACT NVFP4 prefill MoE.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_nvfp4_prefill_2cta_fp32_sm75(
        &self,
        x_fp16: *const c_void,
        topk_ids: *const i32,
        topk_weights: *const f32,
        w13_packed: *const c_void,
        w13_scales: *const c_void,
        w13_gscales: *const f32,
        w2_packed: *const c_void,
        w2_scales: *const c_void,
        w2_gscales: *const f32,
        out_with_shared_fp16: *mut c_void,
        workspace: *mut c_void,
        ws_bytes: usize,
        num_tokens: i32,
        hidden_size: i32,
        inter_size: i32,
        num_experts_local: i32,
        expert_offset: i32,
        top_k: i32,
        down_band_n_tiles: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_nvfp4_prefill_2cta_fp32_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_nvfp4_prefill_2cta_fp32_sm75",
            })?;
        check_status(
            f(
                x_fp16,
                topk_ids,
                topk_weights,
                w13_packed,
                w13_scales,
                w13_gscales,
                w2_packed,
                w2_scales,
                w2_gscales,
                out_with_shared_fp16,
                workspace,
                ws_bytes,
                num_tokens,
                hidden_size,
                inter_size,
                num_experts_local,
                expert_offset,
                top_k,
                down_band_n_tiles,
                stream,
            ),
            "sm75_moe_nvfp4_prefill_2cta_fp32_sm75",
        )
    }

    /* ===================================================================== */
    /* 16. v0.2.2-beta9: FP16 HC Prefill, QSA Rev32K, Strided/Gated & Split  */
    /* ===================================================================== */

    /// v0.2.2-beta9: Single-pass FP16 HC residual combine + (1+w) RMSNorm + optional xn + w_inj.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_stage1_combine_norm_inj_fp16(
        &self,
        hc_streams_fp16: *mut c_void,
        block_out_fp16: *const c_void,
        prev_inj_fp16: *const c_void,
        norm_w_fp16: *const c_void,
        w_inj_fp16: *const c_void,
        out_rrms_fp32: *mut c_void,
        out_inj_fp16: *mut c_void,
        out_xn_fp16_opt: *mut c_void,
        num_tokens: i32,
        hidden_size: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_hc_stage1_combine_norm_inj_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_hc_stage1_combine_norm_inj_fp16",
            })?;
        check_status(
            f(
                hc_streams_fp16,
                block_out_fp16,
                prev_inj_fp16,
                norm_w_fp16,
                w_inj_fp16,
                out_rrms_fp32,
                out_inj_fp16,
                out_xn_fp16_opt,
                num_tokens,
                hidden_size,
                eps,
                stream,
            ),
            "sm75_hc_stage1_combine_norm_inj_fp16",
        )
    }

    /// v0.2.2-beta9: Zero-d_xn SM75 HMMA m16n8k8 HC Stage 2a down projection (`split_k` in `{1, 4}`).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_stage2a_down_hmma_fp16(
        &self,
        hc_streams_fp16: *const c_void,
        rrms_fp32: *const c_void,
        norm_w_fp16: *const c_void,
        w_down_fp16: *const c_void,
        out_down_fp16: *mut c_void,
        workspace_fp32_opt: *mut c_void,
        num_tokens: i32,
        hidden_size: i32,
        rank_dim: i32,
        split_k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_hc_stage2a_down_hmma_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_hc_stage2a_down_hmma_fp16",
            })?;
        check_status(
            f(
                hc_streams_fp16,
                rrms_fp32,
                norm_w_fp16,
                w_down_fp16,
                out_down_fp16,
                workspace_fp32_opt,
                num_tokens,
                hidden_size,
                rank_dim,
                split_k,
                stream,
            ),
            "sm75_hc_stage2a_down_hmma_fp16",
        )
    }

    /// v0.2.2-beta9: SM75 HMMA m16n8k8 fused silu(d_down/4) + w_up + gate_mix FP16 kernel.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_stage2_up_hmma_gate_mix_fp16(
        &self,
        down_fp16: *const c_void,
        w_up_fp16: *const c_void,
        hc_streams_fp16: *const c_void,
        rrms_fp32: *const c_void,
        norm_w_fp16: *const c_void,
        xn_fp16_opt: *const c_void,
        out_block_in_fp16: *mut c_void,
        num_tokens: i32,
        hidden_size: i32,
        rank_dim: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_hc_stage2_up_hmma_gate_mix_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_hc_stage2_up_hmma_gate_mix_fp16",
            })?;
        check_status(
            f(
                down_fp16,
                w_up_fp16,
                hc_streams_fp16,
                rrms_fp32,
                norm_w_fp16,
                xn_fp16_opt,
                out_block_in_fp16,
                num_tokens,
                hidden_size,
                rank_dim,
                stream,
            ),
            "sm75_hc_stage2_up_hmma_gate_mix_fp16",
        )
    }

    /// v0.2.2-beta9: Query device workspace bytes for `sm75_qsa_indexer_rev32k_topk512_fp16`.
    ///
    /// # Safety
    /// `out_bytes` must be a valid writable host pointer.
    pub unsafe fn qsa_indexer_rev32k_workspace_bytes(
        &self,
        max_row_chunk: i32,
        max_vis_blocks: i32,
        out_bytes: *mut u64,
    ) -> Result<()> {
        let f = self
            .fn_qsa_indexer_rev32k_workspace_bytes
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_indexer_rev32k_workspace_bytes",
            })?;
        check_status(
            f(max_row_chunk, max_vis_blocks, out_bytes),
            "sm75_qsa_indexer_rev32k_workspace_bytes",
        )
    }

    /// v0.2.2-beta9: QSA10 Reverse-Latest-32K lossless FP16+FP32 indexer + Top-512.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_indexer_rev32k_topk512_fp16(
        &self,
        q_idx_fp16: *const c_void,
        comp_k_cache_fp16: *const c_void,
        block_table: *const i32,
        head_weights_fp32_opt: *const c_void,
        out_sorted_blocks_i32: *mut i32,
        workspace: *mut c_void,
        workspace_bytes: u64,
        num_rows: i32,
        row_start_offset: i32,
        seq_start_pos: i32,
        max_vis_blocks: i32,
        comp_page_size: i32,
        max_blocks_per_seq: i32,
        idx_dim: i32,
        scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_indexer_rev32k_topk512_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_indexer_rev32k_topk512_fp16",
            })?;
        check_status(
            f(
                q_idx_fp16,
                comp_k_cache_fp16,
                block_table,
                head_weights_fp32_opt,
                out_sorted_blocks_i32,
                workspace,
                workspace_bytes,
                num_rows,
                row_start_offset,
                seq_start_pos,
                max_vis_blocks,
                comp_page_size,
                max_blocks_per_seq,
                idx_dim,
                scale,
                stream,
            ),
            "sm75_qsa_indexer_rev32k_topk512_fp16",
        )
    }

    /// v0.2.2-beta9: Strided warp-level Top-K softmax FP16 router.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn topk_softmax_strided_fp16(
        &self,
        gating_fp16: *const c_void,
        gate_row_stride: i32,
        out_weights_fp32: *mut c_void,
        out_ids_i32: *mut i32,
        num_tokens: i32,
        num_experts: i32,
        top_k: i32,
        renormalize: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_topk_softmax_strided_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_topk_softmax_strided_fp16",
            })?;
        check_status(
            f(
                gating_fp16,
                gate_row_stride,
                out_weights_fp32,
                out_ids_i32,
                num_tokens,
                num_experts,
                top_k,
                renormalize,
                stream,
            ),
            "sm75_topk_softmax_strided_fp16",
        )
    }

    /// v0.2.2-beta9: Fused `fp16(sigmoid(scalar_gate) * silu(g) * u)`.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn silu_and_mul_gated_fp16(
        &self,
        gate_up_fp16: *const c_void,
        scalar_gate_fp16: *const c_void,
        gate_row_stride: i32,
        out_fp16: *mut c_void,
        num_tokens: i32,
        inter_dim: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_silu_and_mul_gated_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_silu_and_mul_gated_fp16",
            })?;
        check_status(
            f(
                gate_up_fp16,
                scalar_gate_fp16,
                gate_row_stride,
                out_fp16,
                num_tokens,
                inter_dim,
                stream,
            ),
            "sm75_silu_and_mul_gated_fp16",
        )
    }

    /// v0.2.2-beta9: Fused `sigmoid(scalar_gate) * silu(g) * u` quantized to INT8 DynamicGroup128.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn silu_mul_gated_to_int8_g128(
        &self,
        gate_up_fp16: *const c_void,
        scalar_gate_fp16: *const c_void,
        gate_row_stride: i32,
        out_q_i8: *mut i8,
        out_scale_fp32: *mut c_void,
        num_tokens: i32,
        inter_dim: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_silu_mul_gated_to_int8_g128
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_silu_mul_gated_to_int8_g128",
            })?;
        check_status(
            f(
                gate_up_fp16,
                scalar_gate_fp16,
                gate_row_stride,
                out_q_i8,
                out_scale_fp32,
                num_tokens,
                inter_dim,
                stream,
            ),
            "sm75_silu_mul_gated_to_int8_g128",
        )
    }

    /// v0.2.2-beta9: Strided GDN causal Conv1D + SiLU + Q/K/V split + Q/K L2Norm FP16.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_conv1d_split_l2norm_strided_fp16(
        &self,
        x_qkv_fp16: *const c_void,
        x_row_stride: i32,
        conv_w_fp16: *const c_void,
        conv_b_fp16: *const c_void,
        conv_state_fp16: *mut c_void,
        cu_seqlens: *const i32,
        state_indices: *const i32,
        out_q_fp16: *mut c_void,
        out_k_fp16: *mut c_void,
        out_v_fp16: *mut c_void,
        num_seqs: i32,
        total_tokens: i32,
        q_heads: i32,
        v_heads: i32,
        head_dim: i32,
        kernel_size: i32,
        l2_eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_conv1d_split_l2norm_strided_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_conv1d_split_l2norm_strided_fp16",
            })?;
        check_status(
            f(
                x_qkv_fp16,
                x_row_stride,
                conv_w_fp16,
                conv_b_fp16,
                conv_state_fp16,
                cu_seqlens,
                state_indices,
                out_q_fp16,
                out_k_fp16,
                out_v_fp16,
                num_seqs,
                total_tokens,
                q_heads,
                v_heads,
                head_dim,
                kernel_size,
                l2_eps,
                stream,
            ),
            "sm75_gdn_conv1d_split_l2norm_strided_fp16",
        )
    }

    /// v0.2.2-beta9: Strided GDN plain RMSNorm * sigmoid(z) gate FP16.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_rmsnorm_sigmoid_gate_strided_fp16(
        &self,
        o_in: *const c_void,
        z_in: *const c_void,
        z_tok_stride: i32,
        norm_w: *const c_void,
        out: *mut c_void,
        num_tokens: i64,
        v_heads: i32,
        head_dim: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_rmsnorm_sigmoid_gate_strided_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_rmsnorm_sigmoid_gate_strided_fp16",
            })?;
        check_status(
            f(
                o_in,
                z_in,
                z_tok_stride,
                norm_w,
                out,
                num_tokens,
                v_heads,
                head_dim,
                eps,
                stream,
            ),
            "sm75_gdn_rmsnorm_sigmoid_gate_strided_fp16",
        )
    }

    /// v0.2.2-beta9: Strided GDN fused sigmoid gating (`ab_in` -> FP32 `g_out`, `beta_out`).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_fused_sigmoid_gating_strided_fp16(
        &self,
        ab_in: *const c_void,
        ab_tok_stride: i32,
        a_log: *const f32,
        dt_bias: *const f32,
        g_out: *mut f32,
        beta_out: *mut f32,
        num_tokens: i64,
        v_heads: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_fused_sigmoid_gating_strided_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_fused_sigmoid_gating_strided_fp16",
            })?;
        check_status(
            f(
                ab_in,
                ab_tok_stride,
                a_log,
                dt_bias,
                g_out,
                beta_out,
                num_tokens,
                v_heads,
                stream,
            ),
            "sm75_gdn_fused_sigmoid_gating_strided_fp16",
        )
    }

    /// v0.2.2-beta9: Split GateUp+SwiGLU stage for 2-CTA/SM FP32_EXACT NVFP4 prefill MoE.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_nvfp4_prefill_2cta_fp32_gateup_sm75(
        &self,
        x_fp16: *const c_void,
        topk_ids: *const i32,
        w13_packed: *const c_void,
        w13_scales: *const c_void,
        w13_gscales: *const f32,
        workspace: *mut c_void,
        ws_bytes: usize,
        num_tokens: i32,
        hidden_size: i32,
        inter_size: i32,
        num_experts_local: i32,
        expert_offset: i32,
        top_k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_nvfp4_prefill_2cta_fp32_gateup_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_nvfp4_prefill_2cta_fp32_gateup_sm75",
            })?;
        check_status(
            f(
                x_fp16,
                topk_ids,
                w13_packed,
                w13_scales,
                w13_gscales,
                workspace,
                ws_bytes,
                num_tokens,
                hidden_size,
                inter_size,
                num_experts_local,
                expert_offset,
                top_k,
                stream,
            ),
            "sm75_moe_nvfp4_prefill_2cta_fp32_gateup_sm75",
        )
    }

    /// v0.2.2-beta9: Split Down+reduce stage for 2-CTA/SM FP32_EXACT NVFP4 prefill MoE.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_nvfp4_prefill_2cta_fp32_down_sm75(
        &self,
        topk_weights: *const f32,
        w2_packed: *const c_void,
        w2_scales: *const c_void,
        w2_gscales: *const f32,
        out_with_shared_fp16: *mut c_void,
        workspace: *mut c_void,
        ws_bytes: usize,
        num_tokens: i32,
        hidden_size: i32,
        inter_size: i32,
        num_experts_local: i32,
        top_k: i32,
        down_band_n_tiles: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_nvfp4_prefill_2cta_fp32_down_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_nvfp4_prefill_2cta_fp32_down_sm75",
            })?;
        check_status(
            f(
                topk_weights,
                w2_packed,
                w2_scales,
                w2_gscales,
                out_with_shared_fp16,
                workspace,
                ws_bytes,
                num_tokens,
                hidden_size,
                inter_size,
                num_experts_local,
                top_k,
                down_band_n_tiles,
                stream,
            ),
            "sm75_moe_nvfp4_prefill_2cta_fp32_down_sm75",
        )
    }

    /// v0.2.2-beta9: Split GateUp+SwiGLU stage for fused NVFP4/FP8 prefill MoE.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_prefill_fused_gateup_sm75(
        &self,
        x_fp16: *const c_void,
        topk_ids: *const i32,
        w13_packed: *const c_void,
        w13_scales: *const c_void,
        w13_gscales: *const f32,
        workspace: *mut c_void,
        ws_bytes: usize,
        num_tokens: i32,
        hidden_size: i32,
        inter_size: i32,
        num_experts_local: i32,
        expert_offset: i32,
        top_k: i32,
        quant_kind: i32,
        accum_mode: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_prefill_fused_gateup_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_prefill_fused_gateup_sm75",
            })?;
        check_status(
            f(
                x_fp16,
                topk_ids,
                w13_packed,
                w13_scales,
                w13_gscales,
                workspace,
                ws_bytes,
                num_tokens,
                hidden_size,
                inter_size,
                num_experts_local,
                expert_offset,
                top_k,
                quant_kind,
                accum_mode,
                stream,
            ),
            "sm75_moe_prefill_fused_gateup_sm75",
        )
    }

    /// v0.2.2-beta9: Split Down+reduce stage for fused NVFP4/FP8 prefill MoE.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_prefill_fused_down_sm75(
        &self,
        topk_weights: *const f32,
        w2_packed: *const c_void,
        w2_scales: *const c_void,
        w2_gscales: *const f32,
        out_with_shared_fp16: *mut c_void,
        workspace: *mut c_void,
        ws_bytes: usize,
        num_tokens: i32,
        hidden_size: i32,
        inter_size: i32,
        num_experts_local: i32,
        top_k: i32,
        quant_kind: i32,
        accum_mode: i32,
        down_band_n_tiles: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_prefill_fused_down_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_prefill_fused_down_sm75",
            })?;
        check_status(
            f(
                topk_weights,
                w2_packed,
                w2_scales,
                w2_gscales,
                out_with_shared_fp16,
                workspace,
                ws_bytes,
                num_tokens,
                hidden_size,
                inter_size,
                num_experts_local,
                top_k,
                quant_kind,
                accum_mode,
                down_band_n_tiles,
                stream,
            ),
            "sm75_moe_prefill_fused_down_sm75",
        )
    }

    /// v0.2.2-beta9: Split GateUp+SwiGLU stage for fused INT8-g128 prefill MoE.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_prefill_fused_int8_g128_gateup_sm75(
        &self,
        x_fp16: *const c_void,
        topk_ids: *const i32,
        w13_int8: *const i8,
        w13_scales_f32: *const f32,
        workspace: *mut c_void,
        ws_bytes: usize,
        num_tokens: i32,
        hidden_size: i32,
        inter_size: i32,
        num_experts_local: i32,
        expert_offset: i32,
        top_k: i32,
        accum_mode: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_prefill_fused_int8_g128_gateup_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_prefill_fused_int8_g128_gateup_sm75",
            })?;
        check_status(
            f(
                x_fp16,
                topk_ids,
                w13_int8,
                w13_scales_f32,
                workspace,
                ws_bytes,
                num_tokens,
                hidden_size,
                inter_size,
                num_experts_local,
                expert_offset,
                top_k,
                accum_mode,
                stream,
            ),
            "sm75_moe_prefill_fused_int8_g128_gateup_sm75",
        )
    }

    /// v0.2.2-beta9: Split Down+reduce stage for fused INT8-g128 prefill MoE.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_prefill_fused_int8_g128_down_sm75(
        &self,
        topk_weights: *const f32,
        w2_int8: *const i8,
        w2_scales_f32: *const f32,
        out_with_shared_fp16: *mut c_void,
        workspace: *mut c_void,
        ws_bytes: usize,
        num_tokens: i32,
        hidden_size: i32,
        inter_size: i32,
        num_experts_local: i32,
        top_k: i32,
        accum_mode: i32,
        down_band_n_tiles: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_prefill_fused_int8_g128_down_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_prefill_fused_int8_g128_down_sm75",
            })?;
        check_status(
            f(
                topk_weights,
                w2_int8,
                w2_scales_f32,
                out_with_shared_fp16,
                workspace,
                ws_bytes,
                num_tokens,
                hidden_size,
                inter_size,
                num_experts_local,
                top_k,
                accum_mode,
                down_band_n_tiles,
                stream,
            ),
            "sm75_moe_prefill_fused_int8_g128_down_sm75",
        )
    }

    /// v0.2.2-beta10: Companion Head-Split DCP2 QSA Bq=4 G=8 BN=32 PTX sparse flash prefill.
    ///
    /// Writes `[2, out_row_stride, num_q_heads / 2, 256]` FP16 output and optional FP32 `(m, l)`
    /// head-split LSE slices for non-blocking pair P2P exchange.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_flash_bq4_g8_bn32_headsplit_ptx(
        &self,
        q_fp16: *const c_void,
        k_cache_fp8: *const c_void,
        v_cache_fp8: *const c_void,
        k_scales: *const f32,
        v_scales: *const f32,
        block_table: *const i32,
        plan_blocks: *const i32,
        plan_masks8: *const u8,
        plan_counts: *const i32,
        local_o_headsplit_fp16: *mut c_void,
        local_lse_headsplit_f32_2: *mut f32,
        num_queries: i32,
        num_q_heads: i32,
        page_size: i32,
        max_blocks_per_seq: i32,
        max_union_blocks: i32,
        group_offset: i32,
        group_count: i32,
        out_row_offset: i32,
        out_row_stride: i32,
        softmax_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_flash_bq4_g8_bn32_headsplit_ptx
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_flash_bq4_g8_bn32_headsplit_ptx",
            })?;
        check_status(
            f(
                q_fp16,
                k_cache_fp8,
                v_cache_fp8,
                k_scales,
                v_scales,
                block_table,
                plan_blocks,
                plan_masks8,
                plan_counts,
                local_o_headsplit_fp16,
                local_lse_headsplit_f32_2,
                num_queries,
                num_q_heads,
                page_size,
                max_blocks_per_seq,
                max_union_blocks,
                group_offset,
                group_count,
                out_row_offset,
                out_row_stride,
                softmax_scale,
                stream,
            ),
            "sm75_qsa_flash_bq4_g8_bn32_headsplit_ptx",
        )
    }

    /// v0.2.2-beta10: Companion Head-Split DCP2 QSA Bq=2 G=8 BN=32 PTX sparse flash prefill.
    ///
    /// Writes `[2, out_row_stride, num_q_heads / 2, 256]` FP16 output and optional FP32 `(m, l)`
    /// head-split LSE slices for non-blocking pair P2P exchange.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_flash_bq2_g8_bn32_headsplit_ptx(
        &self,
        q_fp16: *const c_void,
        k_cache_fp8: *const c_void,
        v_cache_fp8: *const c_void,
        k_scales: *const f32,
        v_scales: *const f32,
        block_table: *const i32,
        plan_blocks: *const i32,
        plan_masks8: *const u8,
        plan_counts: *const i32,
        local_o_headsplit_fp16: *mut c_void,
        local_lse_headsplit_f32_2: *mut f32,
        num_queries: i32,
        num_q_heads: i32,
        page_size: i32,
        max_blocks_per_seq: i32,
        max_union_blocks: i32,
        group_offset: i32,
        group_count: i32,
        out_row_offset: i32,
        out_row_stride: i32,
        softmax_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_flash_bq2_g8_bn32_headsplit_ptx
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_flash_bq2_g8_bn32_headsplit_ptx",
            })?;
        check_status(
            f(
                q_fp16,
                k_cache_fp8,
                v_cache_fp8,
                k_scales,
                v_scales,
                block_table,
                plan_blocks,
                plan_masks8,
                plan_counts,
                local_o_headsplit_fp16,
                local_lse_headsplit_f32_2,
                num_queries,
                num_q_heads,
                page_size,
                max_blocks_per_seq,
                max_union_blocks,
                group_offset,
                group_count,
                out_row_offset,
                out_row_stride,
                softmax_scale,
                stream,
            ),
            "sm75_qsa_flash_bq2_g8_bn32_headsplit_ptx",
        )
    }

    /* ===================================================================== */
    /* 18. v0.2.2-beta11 PR #797 Full INT8 Turbo (Opt-In Int8Speed Only)     */
    /* ===================================================================== */

    /// v0.2.2-beta11 (Pillar A): Quantize FP16 `[num_elems]` -> packed dual-section INT8-g128
    /// `[int8_t q[num_elems] | float scale[num_elems/128]]` (`132 B / 128 elems`).
    ///
    /// # Safety
    /// Device pointers and `stream` must be valid for the active CUDA context.
    pub unsafe fn ar_quant_fp16_to_int8_g128(
        &self,
        in_fp16: *const c_void,
        out_packed: *mut c_void,
        num_elems: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_ar_quant_fp16_to_int8_g128
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_ar_quant_fp16_to_int8_g128",
            })?;
        check_status(
            f(in_fp16, out_packed, num_elems, stream),
            "sm75_ar_quant_fp16_to_int8_g128",
        )
    }

    /// v0.2.2-beta11 (Pillar A): Dequantize packed dual-section INT8-g128 -> FP16 `[num_elems]`.
    ///
    /// # Safety
    /// Device pointers and `stream` must be valid for the active CUDA context.
    pub unsafe fn ar_dequant_int8_g128_to_fp16(
        &self,
        in_packed: *const c_void,
        out_fp16: *mut c_void,
        num_elems: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_ar_dequant_int8_g128_to_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_ar_dequant_int8_g128_to_fp16",
            })?;
        check_status(
            f(in_packed, out_fp16, num_elems, stream),
            "sm75_ar_dequant_int8_g128_to_fp16",
        )
    }

    /// v0.2.2-beta11 (Pillar A): Fused P2P pair reduce of two INT8-g128 halves in FP32 -> INT8-g128
    /// (alias-safe for `out_packed == local_a_packed`).
    ///
    /// # Safety
    /// Device pointers and `stream` must be valid for the active CUDA context.
    pub unsafe fn p2p_pair_reduce_int8_g128_to_int8_g128(
        &self,
        local_a_packed: *const c_void,
        peer_b_packed: *const c_void,
        out_packed: *mut c_void,
        num_elems: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_pair_reduce_int8_g128_to_int8_g128
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_pair_reduce_int8_g128_to_int8_g128",
            })?;
        check_status(
            f(local_a_packed, peer_b_packed, out_packed, num_elems, stream),
            "sm75_p2p_pair_reduce_int8_g128_to_int8_g128",
        )
    }

    /// v0.2.2-beta11 (Pillar A): Fused P2P pair reduce of two INT8-g128 halves in FP32 -> FP16.
    ///
    /// # Safety
    /// Device pointers and `stream` must be valid for the active CUDA context.
    pub unsafe fn p2p_pair_reduce_int8_g128_to_fp16(
        &self,
        local_a_packed: *const c_void,
        peer_b_packed: *const c_void,
        out_fp16: *mut c_void,
        num_elems: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_pair_reduce_int8_g128_to_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_pair_reduce_int8_g128_to_fp16",
            })?;
        check_status(
            f(local_a_packed, peer_b_packed, out_fp16, num_elems, stream),
            "sm75_p2p_pair_reduce_int8_g128_to_fp16",
        )
    }

    /// v0.2.2-beta11 (Pillar A): BAR1 SP4 INT8-g128 ReduceScatter (quant-on-push, FP32 balanced sum).
    ///
    /// # Safety
    /// Peer pointers, signal pointers, device buffers, and `stream` must be valid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_push_reducescatter4_int8_g128(
        &self,
        peer_stage_ptrs: *const *mut c_void,
        local_in_fp16: *const c_void,
        local_shard_out_fp16: *mut c_void,
        peer_signal_ptrs: *const *mut u32,
        local_signal_ptr: *mut u32,
        step_seq: u32,
        rank: i32,
        world_size: i32,
        total_elems: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_push_reducescatter4_int8_g128
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_push_reducescatter4_int8_g128",
            })?;
        check_status(
            f(
                peer_stage_ptrs,
                local_in_fp16,
                local_shard_out_fp16,
                peer_signal_ptrs,
                local_signal_ptr,
                step_seq,
                rank,
                world_size,
                total_elems,
                stream,
            ),
            "sm75_p2p_push_reducescatter4_int8_g128",
        )
    }

    /// v0.2.2-beta11 (Pillar A): BAR1 SP4 INT8-g128 AllGather (quant-on-push, dequant-on-recv).
    ///
    /// # Safety
    /// Peer pointers, signal pointers, device buffers, and `stream` must be valid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_push_allgather4_int8_g128(
        &self,
        peer_out_ptrs: *const *mut c_void,
        local_shard_in_fp16: *const c_void,
        local_out_fp16: *mut c_void,
        peer_signal_ptrs: *const *mut u32,
        local_signal_ptr: *mut u32,
        step_seq: u32,
        rank: i32,
        world_size: i32,
        shard_elems: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_push_allgather4_int8_g128
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_push_allgather4_int8_g128",
            })?;
        check_status(
            f(
                peer_out_ptrs,
                local_shard_in_fp16,
                local_out_fp16,
                peer_signal_ptrs,
                local_signal_ptr,
                step_seq,
                rank,
                world_size,
                shard_elems,
                stream,
            ),
            "sm75_p2p_push_allgather4_int8_g128",
        )
    }

    /// v0.2.2-beta11 (Pillar B): QSA Pool-2 Compress4 Store into Page-Local SoA INT8 (`132 B/blk`).
    ///
    /// # Safety
    /// Device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_compress_store_int8_soa(
        &self,
        raw_k_in: *const c_void,
        positions: *const i64,
        rope_positions: *const i64,
        token_to_req: *const i32,
        raw_k_ring: *mut c_void,
        k_ln_weight: *const c_void,
        comp_block_table: *const i32,
        compressed_k_cache: *mut c_void,
        num_tokens: i32,
        idx_dim: i32,
        compress_ratio: i32,
        ring_cap: i32,
        page_size: i32,
        comp_table_width: i32,
        rotary_dim: i32,
        rope_theta: f32,
        rms_eps: f32,
        gemma_mode: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_compress_store_int8_soa
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_compress_store_int8_soa",
            })?;
        check_status(
            f(
                raw_k_in,
                positions,
                rope_positions,
                token_to_req,
                raw_k_ring,
                k_ln_weight,
                comp_block_table,
                compressed_k_cache,
                num_tokens,
                idx_dim,
                compress_ratio,
                ring_cap,
                page_size,
                comp_table_width,
                rotary_dim,
                rope_theta,
                rms_eps,
                gemma_mode,
                stream,
            ),
            "sm75_qsa_compress_store_int8_soa",
        )
    }

    /// v0.2.2-beta11 (Pillar B): CUDA-Graph-safe `__dp4a` Decode/Verify (`M=1..8`) Pool-2 INT8-SoA scorer.
    ///
    /// # Safety
    /// Device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_scorer_dp4a_int8_soa(
        &self,
        q_idx: *const c_void,
        compressed_k_cache: *const c_void,
        comp_block_table: *const i32,
        token_to_req: *const i32,
        visible_blocks: *const i32,
        index_weights: *const f32,
        scores_out: *mut f32,
        num_tokens: i32,
        num_reqs: i32,
        decode_query_len: i32,
        idx_heads: i32,
        idx_dim: i32,
        page_size: i32,
        comp_table_width: i32,
        max_comp_blocks: i32,
        scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_scorer_dp4a_int8_soa
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_scorer_dp4a_int8_soa",
            })?;
        check_status(
            f(
                q_idx,
                compressed_k_cache,
                comp_block_table,
                token_to_req,
                visible_blocks,
                index_weights,
                scores_out,
                num_tokens,
                num_reqs,
                decode_query_len,
                idx_heads,
                idx_dim,
                page_size,
                comp_table_width,
                max_comp_blocks,
                scale,
                stream,
            ),
            "sm75_qsa_scorer_dp4a_int8_soa",
        )
    }

    /// v0.2.2-beta11 (Pillar B): Ranged Pool-2 INT8-SoA -> FP16 dequant for rare eager fallback & tests.
    ///
    /// # Safety
    /// Device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_dequant_pool2_int8_soa_to_fp16(
        &self,
        compressed_k_cache: *const c_void,
        block_table: *const i32,
        out_fp16: *mut c_void,
        k_start: i32,
        num_blocks_out: i32,
        num_kv_blocks: i32,
        comp_page_size: i32,
        max_blocks_per_seq: i32,
        idx_dim: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_dequant_pool2_int8_soa_to_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_dequant_pool2_int8_soa_to_fp16",
            })?;
        check_status(
            f(
                compressed_k_cache,
                block_table,
                out_fp16,
                k_start,
                num_blocks_out,
                num_kv_blocks,
                comp_page_size,
                max_blocks_per_seq,
                idx_dim,
                stream,
            ),
            "sm75_qsa_dequant_pool2_int8_soa_to_fp16",
        )
    }

    /// v0.2.2-beta11 (Pillar B): 130-TOPS SM75 INT8 IMMA (`m8n8k16.s8`) Rev32K Top-512 QSA Indexer.
    ///
    /// # Safety
    /// Device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_indexer_rev32k_int8_soa_sm75(
        &self,
        q_idx_fp16: *const c_void,
        comp_k_cache_int8_soa: *const c_void,
        block_table: *const i32,
        head_weights_fp32_opt: *const c_void,
        out_sorted_blocks_i32: *mut i32,
        workspace: *mut c_void,
        workspace_bytes: u64,
        num_rows: i32,
        row_start_offset: i32,
        seq_start_pos: i32,
        max_vis_blocks: i32,
        comp_page_size: i32,
        max_blocks_per_seq: i32,
        idx_dim: i32,
        scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_indexer_rev32k_int8_soa_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_indexer_rev32k_int8_soa_sm75",
            })?;
        check_status(
            f(
                q_idx_fp16,
                comp_k_cache_int8_soa,
                block_table,
                head_weights_fp32_opt,
                out_sorted_blocks_i32,
                workspace,
                workspace_bytes,
                num_rows,
                row_start_offset,
                seq_start_pos,
                max_vis_blocks,
                comp_page_size,
                max_blocks_per_seq,
                idx_dim,
                scale,
                stream,
            ),
            "sm75_qsa_indexer_rev32k_int8_soa_sm75",
        )
    }

    /// v0.2.2-beta11 (Pillar C-1): Fused 256T 130-TOPS HC Stage 2a Down IMMA + `silu(x / hc_count)` +
    /// DynamicGroup128 INT8 quantize directly into `(out_down_q_int8, out_down_s_fp32)`.
    ///
    /// # Safety
    /// Device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_stage2a_down_imma_silu_sm75(
        &self,
        x_q_int8: *const i8,
        x_s_fp32: *const f32,
        w_down_int8: *const i8,
        w_down_s_fp32: *const f32,
        out_down_q_int8: *mut i8,
        out_down_s_fp32: *mut f32,
        rows: i32,
        bottleneck_dim: i32,
        k_dim: i32,
        hc_count: i32,
        bs_is_humming_layout: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_hc_stage2a_down_imma_silu_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_hc_stage2a_down_imma_silu_sm75",
            })?;
        check_status(
            f(
                x_q_int8,
                x_s_fp32,
                w_down_int8,
                w_down_s_fp32,
                out_down_q_int8,
                out_down_s_fp32,
                rows,
                bottleneck_dim,
                k_dim,
                hc_count,
                bs_is_humming_layout,
                stream,
            ),
            "sm75_hc_stage2a_down_imma_silu_sm75",
        )
    }
}
