use super::{
    ptr_align_bucket, warn_cublaslt_fallback_once, CudaRuntime, CudaStream, DeviceBuffer,
    CUBLASLT_HEURISTIC_CANDIDATES, CUBLAS_COMPUTE_32I, CUDA_R_32I, CUDA_R_8I,
    MAX_CUBLASLT_CACHE_ENTRIES,
};
use crate::ffi::{
    CublasLtApi, CublasLtMatmulAlgo, CublasLtMatmulHeuristicResult, CUBLASLT_MATMUL_DESC_TRANSA,
    CUBLASLT_MATMUL_DESC_TRANSB, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,
    CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, CUBLASLT_REDUCTION_SCHEME_MASK,
    CUBLASLT_SAFE_REDUCTION_SCHEME_MASK, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_STATUS_SUCCESS, CUDA_R_16F, CUDA_R_32F,
};
use libc::{c_int, c_void};
use parking_lot::Mutex;
use sm75_core::{Result, Sm75Error};
use std::collections::HashMap;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct CublasLtGemmKey {
    pub(super) m: i32,
    pub(super) n: i32,
    pub(super) k: i32,
    pub(super) lda: i64,
    pub(super) ldb: i64,
    pub(super) ldc: i64,
    pub(super) alpha_bits: u32,
    pub(super) beta_bits: u32,
    pub(super) align_a: u32,
    pub(super) align_b: u32,
    pub(super) align_c: u32,
    pub(super) is_i8_i32: bool,
}

impl CublasLtGemmKey {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn row_major_nt(
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        beta: f32,
        b_as_a_cm: *const c_void,
        a_as_b_cm: *const c_void,
        c_cm: *const c_void,
    ) -> Self {
        Self {
            m,
            n,
            k,
            lda: k as i64,
            ldb: k as i64,
            ldc: n as i64,
            alpha_bits: alpha.to_bits(),
            beta_bits: beta.to_bits(),
            align_a: ptr_align_bucket(b_as_a_cm),
            align_b: ptr_align_bucket(a_as_b_cm),
            align_c: ptr_align_bucket(c_cm),
            is_i8_i32: false,
        }
    }

    #[inline]
    pub(super) fn row_major_nt_i8(
        m: i32,
        n: i32,
        k: i32,
        b_as_a_cm: *const c_void,
        a_as_b_cm: *const c_void,
        c_cm: *const c_void,
    ) -> Self {
        Self {
            m,
            n,
            k,
            lda: k as i64,
            ldb: k as i64,
            ldc: n as i64,
            alpha_bits: 1u32,
            beta_bits: 0u32,
            align_a: ptr_align_bucket(b_as_a_cm),
            align_b: ptr_align_bucket(a_as_b_cm),
            align_c: ptr_align_bucket(c_cm),
            is_i8_i32: true,
        }
    }
}

pub(super) struct CachedCublasLtPlan {
    matmul_desc: *mut c_void,
    a_desc: *mut c_void,
    b_desc: *mut c_void,
    c_desc: *mut c_void,
    algo: CublasLtMatmulAlgo,
    workspace_size: usize,
}

pub(super) struct CublasLtState {
    pub(super) runtime: Arc<CudaRuntime>,
    pub(super) handle: *mut c_void,
    pub(super) workspace: Option<DeviceBuffer>,
    pub(super) cache: HashMap<CublasLtGemmKey, Option<CachedCublasLtPlan>>,
}

unsafe impl Send for CublasLtState {}

impl CublasLtState {
    fn destroy_descriptors(
        lt_api: &CublasLtApi,
        matmul_desc: *mut c_void,
        a_desc: *mut c_void,
        b_desc: *mut c_void,
        c_desc: *mut c_void,
        pref: *mut c_void,
    ) {
        if !pref.is_null() {
            let _ = unsafe { (lt_api.matmul_preference_destroy)(pref) };
        }
        if !c_desc.is_null() {
            let _ = unsafe { (lt_api.matrix_layout_destroy)(c_desc) };
        }
        if !b_desc.is_null() {
            let _ = unsafe { (lt_api.matrix_layout_destroy)(b_desc) };
        }
        if !a_desc.is_null() {
            let _ = unsafe { (lt_api.matrix_layout_destroy)(a_desc) };
        }
        if !matmul_desc.is_null() {
            let _ = unsafe { (lt_api.matmul_desc_destroy)(matmul_desc) };
        }
    }

    fn clear_cache_entries(
        cache: &mut HashMap<CublasLtGemmKey, Option<CachedCublasLtPlan>>,
        lt_api: &CublasLtApi,
    ) {
        for (_, entry) in cache.drain() {
            if let Some(plan) = entry {
                Self::destroy_descriptors(
                    lt_api,
                    plan.matmul_desc,
                    plan.a_desc,
                    plan.b_desc,
                    plan.c_desc,
                    std::ptr::null_mut(),
                );
            }
        }
    }

    fn build_plan(&self, lt_api: &CublasLtApi, key: CublasLtGemmKey) -> Option<CachedCublasLtPlan> {
        let mut matmul_desc: *mut c_void = std::ptr::null_mut();
        let mut a_desc: *mut c_void = std::ptr::null_mut();
        let mut b_desc: *mut c_void = std::ptr::null_mut();
        let mut c_desc: *mut c_void = std::ptr::null_mut();
        let mut pref: *mut c_void = std::ptr::null_mut();

        let cleanup = |md, ad, bd, cd, pr| {
            Self::destroy_descriptors(lt_api, md, ad, bd, cd, pr);
        };

        // 1. Operation descriptor: FP32 (for FP16 GEMM) or INT32 (for INT8 IMMA GEMM),
        //    col-major op(A)=T, op(B)=N.
        let (compute_type, scale_type, ab_dtype, cd_dtype) = if key.is_i8_i32 {
            (CUBLAS_COMPUTE_32I, CUDA_R_32I, CUDA_R_8I, CUDA_R_32I)
        } else {
            (CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F)
        };
        if unsafe { (lt_api.matmul_desc_create)(&mut matmul_desc, compute_type, scale_type) }
            != CUBLAS_STATUS_SUCCESS
        {
            cleanup(matmul_desc, a_desc, b_desc, c_desc, pref);
            return None;
        }
        let trans_a: c_int = CUBLAS_OP_T;
        let trans_b: c_int = CUBLAS_OP_N;
        if unsafe {
            (lt_api.matmul_desc_set_attribute)(
                matmul_desc,
                CUBLASLT_MATMUL_DESC_TRANSA,
                (&trans_a as *const c_int) as *const c_void,
                std::mem::size_of::<c_int>(),
            )
        } != CUBLAS_STATUS_SUCCESS
            || unsafe {
                (lt_api.matmul_desc_set_attribute)(
                    matmul_desc,
                    CUBLASLT_MATMUL_DESC_TRANSB,
                    (&trans_b as *const c_int) as *const c_void,
                    std::mem::size_of::<c_int>(),
                )
            } != CUBLAS_STATUS_SUCCESS
        {
            cleanup(matmul_desc, a_desc, b_desc, c_desc, pref);
            return None;
        }

        // 2. Column-major matrix storage layouts matching row-major C[M, N] = A[M, K] @ B[N, K]^T:
        //    A_cm (= B) is [K, N] ld=K; B_cm (= A) is [K, M] ld=K; C_cm (= C) is [N, M] ld=N.
        if unsafe {
            (lt_api.matrix_layout_create)(
                &mut a_desc,
                ab_dtype,
                key.k as u64,
                key.n as u64,
                key.lda,
            )
        } != CUBLAS_STATUS_SUCCESS
            || unsafe {
                (lt_api.matrix_layout_create)(
                    &mut b_desc,
                    ab_dtype,
                    key.k as u64,
                    key.m as u64,
                    key.ldb,
                )
            } != CUBLAS_STATUS_SUCCESS
            || unsafe {
                (lt_api.matrix_layout_create)(
                    &mut c_desc,
                    cd_dtype,
                    key.n as u64,
                    key.m as u64,
                    key.ldc,
                )
            } != CUBLAS_STATUS_SUCCESS
        {
            cleanup(matmul_desc, a_desc, b_desc, c_desc, pref);
            return None;
        }

        // 3. Heuristic preference (#2010): strictly forbid REDUCTION_SCHEME_INPLACE on FP16.
        //    For INT32 outputs (`CUBLAS_COMPUTE_32I`), all reduction schemes are exact.
        if unsafe { (lt_api.matmul_preference_create)(&mut pref) } != CUBLAS_STATUS_SUCCESS {
            cleanup(matmul_desc, a_desc, b_desc, c_desc, pref);
            return None;
        }
        let max_ws_bytes = self.workspace.as_ref().map_or(0u64, |w| w.len() as u64);
        let red_mask: u32 = if key.is_i8_i32 {
            CUBLASLT_REDUCTION_SCHEME_MASK
        } else {
            CUBLASLT_SAFE_REDUCTION_SCHEME_MASK
        };
        let align_a: u32 = key.align_a;
        let align_b: u32 = key.align_b;
        let align_c: u32 = key.align_c;
        if unsafe {
            (lt_api.matmul_preference_set_attribute)(
                pref,
                CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                (&red_mask as *const u32) as *const c_void,
                std::mem::size_of::<u32>(),
            )
        } != CUBLAS_STATUS_SUCCESS
            || unsafe {
                (lt_api.matmul_preference_set_attribute)(
                    pref,
                    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    (&max_ws_bytes as *const u64) as *const c_void,
                    std::mem::size_of::<u64>(),
                )
            } != CUBLAS_STATUS_SUCCESS
            || unsafe {
                (lt_api.matmul_preference_set_attribute)(
                    pref,
                    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                    (&align_a as *const u32) as *const c_void,
                    std::mem::size_of::<u32>(),
                )
            } != CUBLAS_STATUS_SUCCESS
            || unsafe {
                (lt_api.matmul_preference_set_attribute)(
                    pref,
                    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                    (&align_b as *const u32) as *const c_void,
                    std::mem::size_of::<u32>(),
                )
            } != CUBLAS_STATUS_SUCCESS
            || unsafe {
                (lt_api.matmul_preference_set_attribute)(
                    pref,
                    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                    (&align_c as *const u32) as *const c_void,
                    std::mem::size_of::<u32>(),
                )
            } != CUBLAS_STATUS_SUCCESS
            || unsafe {
                (lt_api.matmul_preference_set_attribute)(
                    pref,
                    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,
                    (&align_c as *const u32) as *const c_void,
                    std::mem::size_of::<u32>(),
                )
            } != CUBLAS_STATUS_SUCCESS
        {
            cleanup(matmul_desc, a_desc, b_desc, c_desc, pref);
            return None;
        }

        // 4. Query SM75-native heuristic candidates (never hardcode SM70-only algo_id=21).
        let mut results = [CublasLtMatmulHeuristicResult::default(); CUBLASLT_HEURISTIC_CANDIDATES];
        let mut returned_count: c_int = 0;
        let rc = unsafe {
            (lt_api.matmul_algo_get_heuristic)(
                self.handle,
                matmul_desc,
                a_desc,
                b_desc,
                c_desc,
                c_desc,
                pref,
                CUBLASLT_HEURISTIC_CANDIDATES as c_int,
                results.as_mut_ptr(),
                &mut returned_count,
            )
        };
        let _ = unsafe { (lt_api.matmul_preference_destroy)(pref) };
        pref = std::ptr::null_mut();

        if rc != CUBLAS_STATUS_SUCCESS || returned_count <= 0 {
            cleanup(matmul_desc, a_desc, b_desc, c_desc, pref);
            return None;
        }

        let n_algos = (returned_count.max(0) as usize).min(results.len());
        let chosen = results[..n_algos].iter().find(|r| {
            r.state == CUBLAS_STATUS_SUCCESS && (r.workspace_size as u64) <= max_ws_bytes
        });

        match chosen {
            Some(best) => Some(CachedCublasLtPlan {
                matmul_desc,
                a_desc,
                b_desc,
                c_desc,
                algo: best.algo,
                workspace_size: best.workspace_size,
            }),
            None => {
                cleanup(matmul_desc, a_desc, b_desc, c_desc, pref);
                None
            }
        }
    }
}

impl Drop for CublasLtState {
    fn drop(&mut self) {
        if let Some(lt_api) = self.runtime.cublas_lt.as_ref() {
            Self::clear_cache_entries(&mut self.cache, lt_api);
            if !self.handle.is_null() {
                let _ = unsafe { (lt_api.destroy)(self.handle) };
                self.handle = std::ptr::null_mut();
            }
        }
    }
}

/// Dynamic cuBLAS handle with SM75 Tensor Core math and cached cuBLASLt Split-K safe GEMM (#2010).
pub struct CublasHandle {
    pub(super) runtime: Arc<CudaRuntime>,
    pub(super) raw: *mut c_void,
    pub(super) current_stream: AtomicPtr<c_void>,
    pub(super) lt_state: Option<Mutex<CublasLtState>>,
}

unsafe impl Send for CublasHandle {}

impl CublasHandle {
    pub fn set_stream(&self, stream: &CudaStream) -> Result<()> {
        self.current_stream.store(stream.raw(), Ordering::Release);
        if let (Some(api), false) = (self.runtime.cublas.as_ref(), self.raw.is_null()) {
            let rc = unsafe { (api.set_stream)(self.raw, stream.raw()) };
            if rc != CUBLAS_STATUS_SUCCESS {
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!("cublasSetStream_v2 failed: {rc}"),
                });
            }
        }
        Ok(())
    }

    /// True when cuBLASLt or `cublasGemmEx` INT8 Tensor Core execution is available on this handle.
    #[inline]
    pub fn is_int8_tensor_core_available(&self) -> bool {
        self.raw.is_null()
            || self.runtime.cublas_lt.is_some()
            || self
                .runtime
                .cublas
                .as_ref()
                .and_then(|api| api.gemm_ex)
                .is_some()
    }

    /// Row-major `C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N]` in FP16 with FP32 accumulate
    /// on the currently bound cuBLAS stream.
    ///
    /// Uses cached `cublasLtMatmul` with `CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK = NONE | COMPUTE_TYPE`
    /// (#2010) to prevent SM75 FP16 in-place Split-K corruption, falling back to `cublasGemmEx`
    /// with a one-time structured warning only when `libcublasLt.so` is absent or no heuristic matches.
    ///
    /// # Safety
    /// `a`, `b`, `c` must point to valid device FP16 tensors of matching shapes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_f16_row_major_nt(
        &self,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const c_void,
        b: *const c_void,
        beta: f32,
        c: *mut c_void,
    ) -> Result<()> {
        let stream_raw = self.current_stream.load(Ordering::Acquire);
        self.gemm_f16_row_major_nt_raw_stream(m, n, k, alpha, a, b, beta, c, stream_raw, None)
    }

    /// Explicit-stream variant of [`Self::gemm_f16_row_major_nt`] (`CUBLAS_COMPUTE_32F`) for
    /// 2-stream Prefill overlap without mutating the handle stream when cuBLASLt is active.
    ///
    /// # Safety
    /// `a`, `b`, `c` must point to valid device FP16 tensors of matching shapes on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_f16_row_major_nt_on_stream(
        &self,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const c_void,
        b: *const c_void,
        beta: f32,
        c: *mut c_void,
        stream: &CudaStream,
    ) -> Result<()> {
        self.gemm_f16_row_major_nt_raw_stream(
            m,
            n,
            k,
            alpha,
            a,
            b,
            beta,
            c,
            stream.raw(),
            Some(stream),
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn gemm_f16_row_major_nt_raw_stream(
        &self,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const c_void,
        b: *const c_void,
        beta: f32,
        c: *mut c_void,
        stream_raw: *mut c_void,
        explicit_stream: Option<&CudaStream>,
    ) -> Result<()> {
        if self.raw.is_null() {
            return Ok(());
        }

        if m > 0 && n > 0 && k > 0 {
            if let (Some(lt_api), Some(lt_mutex)) =
                (self.runtime.cublas_lt.as_ref(), self.lt_state.as_ref())
            {
                let key = CublasLtGemmKey::row_major_nt(
                    m,
                    n,
                    k,
                    alpha,
                    beta,
                    b,
                    a,
                    c as *const c_void,
                );
                let mut state = lt_mutex.lock();
                if !state.cache.contains_key(&key) {
                    if state.cache.len() >= MAX_CUBLASLT_CACHE_ENTRIES {
                        CublasLtState::clear_cache_entries(&mut state.cache, lt_api);
                    }
                    let built = state.build_plan(lt_api, key);
                    if built.is_none() {
                        warn_cublaslt_fallback_once(
                            "cublasLtMatmulAlgoGetHeuristic returned no safe candidate",
                            m,
                            n,
                            k,
                        );
                    }
                    state.cache.insert(key, built);
                }
                let state_ref: &CublasLtState = &state;
                if let Some(Some(plan)) = state_ref.cache.get(&key) {
                    let (ws_ptr, ws_bytes) = if plan.workspace_size == 0 {
                        (std::ptr::null_mut(), 0usize)
                    } else if let Some(ref ws) = state_ref.workspace {
                        (ws.raw_mut_ptr(), ws.len())
                    } else {
                        (std::ptr::null_mut(), 0usize)
                    };
                    let rc = (lt_api.matmul)(
                        state_ref.handle,
                        plan.matmul_desc,
                        (&alpha as *const f32) as *const c_void,
                        b,
                        plan.a_desc,
                        a,
                        plan.b_desc,
                        (&beta as *const f32) as *const c_void,
                        c as *const c_void,
                        plan.c_desc,
                        c,
                        plan.c_desc,
                        &plan.algo as *const CublasLtMatmulAlgo,
                        ws_ptr,
                        ws_bytes,
                        stream_raw,
                    );
                    if rc != CUBLAS_STATUS_SUCCESS {
                        return Err(Sm75Error::Cuda {
                            code: rc,
                            msg: format!(
                                "cublasLtMatmul(m={m}, n={n}, k={k}) failed with status {rc}"
                            ),
                        });
                    }
                    return Ok(());
                }
            } else {
                warn_cublaslt_fallback_once("libcublasLt.so unavailable on host", m, n, k);
            }
        }

        if let Some(stream) = explicit_stream {
            self.set_stream(stream)?;
        }
        if let Some(api) = self.runtime.cublas.as_ref() {
            let gemm_ex = api.gemm_ex.ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "cublasGemmEx symbol missing".to_string(),
            })?;
            // Column-major C^T[N, M] = B^T[N, K]^T @ A^T[K, M] => transa=T, transb=N.
            // Never use SM70-only algo_id=21; default Tensor Core path is safe fallback.
            let rc = gemm_ex(
                self.raw,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n,
                m,
                k,
                (&alpha as *const f32) as *const c_void,
                b,
                CUDA_R_16F,
                k,
                a,
                CUDA_R_16F,
                k,
                (&beta as *const f32) as *const c_void,
                c,
                CUDA_R_16F,
                n,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            );
            if rc != CUBLAS_STATUS_SUCCESS {
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!("cublasGemmEx failed with status {rc}"),
                });
            }
        }
        Ok(())
    }

    /// Row-major INT8 Tensor-Core GEMM `C_i32[M, N] = A_i8[M, K] @ B_i8[N, K]^T` using
    /// cached `cublasLtMatmul` (`CUDA_R_8I`, `CUBLAS_COMPUTE_32I`, `CUDA_R_32I`), falling back
    /// cleanly to `cublasGemmEx` (`CUBLAS_COMPUTE_32I`) when `libcublasLt.so` is absent or no
    /// heuristic matches.
    ///
    /// # Safety
    /// `d_a_i8`, `d_b_i8`, and `d_c_i32` must be valid device addresses for row-major
    /// `A[M, K]` (`i8`), `B[N, K]` (`i8`), and `C[M, N]` (`i32`) on the active CUDA device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_i8_row_major_nt(
        &self,
        m: i32,
        n: i32,
        k: i32,
        d_a_i8: u64,
        d_b_i8: u64,
        d_c_i32: u64,
        stream: &CudaStream,
    ) -> Result<()> {
        if m < 0 || n < 0 || k < 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "gemm_i8_row_major_nt negative dims: m={m}, n={n}, k={k}"
            )));
        }
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let a_ptr = d_a_i8 as usize as *const c_void;
        let b_ptr = d_b_i8 as usize as *const c_void;
        let c_ptr = d_c_i32 as usize as *mut c_void;

        if self.raw.is_null() {
            if self.runtime.is_mock() && d_a_i8 != 0 && d_b_i8 != 0 && d_c_i32 != 0 {
                let a_slice = std::slice::from_raw_parts(a_ptr as *const i8, (m as usize) * (k as usize));
                let b_slice = std::slice::from_raw_parts(b_ptr as *const i8, (n as usize) * (k as usize));
                let c_slice = std::slice::from_raw_parts_mut(c_ptr as *mut i32, (m as usize) * (n as usize));
                for row in 0..(m as usize) {
                    let a_row = &a_slice[row * (k as usize)..(row + 1) * (k as usize)];
                    for col in 0..(n as usize) {
                        let b_row = &b_slice[col * (k as usize)..(col + 1) * (k as usize)];
                        let mut acc: i32 = 0;
                        for kk in 0..(k as usize) {
                            acc = acc.wrapping_add((a_row[kk] as i32) * (b_row[kk] as i32));
                        }
                        c_slice[row * (n as usize) + col] = acc;
                    }
                }
            }
            return Ok(());
        }

        let alpha_i32: i32 = 1;
        let beta_i32: i32 = 0;

        if let (Some(lt_api), Some(lt_mutex)) =
            (self.runtime.cublas_lt.as_ref(), self.lt_state.as_ref())
        {
            let key = CublasLtGemmKey::row_major_nt_i8(m, n, k, b_ptr, a_ptr, c_ptr as *const c_void);
            let mut state = lt_mutex.lock();
            if !state.cache.contains_key(&key) {
                if state.cache.len() >= MAX_CUBLASLT_CACHE_ENTRIES {
                    CublasLtState::clear_cache_entries(&mut state.cache, lt_api);
                }
                let built = state.build_plan(lt_api, key);
                state.cache.insert(key, built);
            }
            let state_ref: &CublasLtState = &state;
            if let Some(Some(plan)) = state_ref.cache.get(&key) {
                let (ws_ptr, ws_bytes) = if plan.workspace_size == 0 {
                    (std::ptr::null_mut(), 0usize)
                } else if let Some(ref ws) = state_ref.workspace {
                    (ws.raw_mut_ptr(), ws.len())
                } else {
                    (std::ptr::null_mut(), 0usize)
                };
                let rc = (lt_api.matmul)(
                    state_ref.handle,
                    plan.matmul_desc,
                    (&alpha_i32 as *const i32) as *const c_void,
                    b_ptr,
                    plan.a_desc,
                    a_ptr,
                    plan.b_desc,
                    (&beta_i32 as *const i32) as *const c_void,
                    c_ptr as *const c_void,
                    plan.c_desc,
                    c_ptr,
                    plan.c_desc,
                    &plan.algo as *const CublasLtMatmulAlgo,
                    ws_ptr,
                    ws_bytes,
                    stream.raw(),
                );
                if rc != CUBLAS_STATUS_SUCCESS {
                    return Err(Sm75Error::Cuda {
                        code: rc,
                        msg: format!(
                            "cublasLtMatmul(INT8, m={m}, n={n}, k={k}) failed with status {rc}"
                        ),
                    });
                }
                return Ok(());
            }
        }

        self.set_stream(stream)?;
        if let Some(api) = self.runtime.cublas.as_ref() {
            let gemm_ex = api.gemm_ex.ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "cublasGemmEx symbol missing for INT8 fallback".to_string(),
            })?;
            let rc = gemm_ex(
                self.raw,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n,
                m,
                k,
                (&alpha_i32 as *const i32) as *const c_void,
                b_ptr,
                CUDA_R_8I,
                k,
                a_ptr,
                CUDA_R_8I,
                k,
                (&beta_i32 as *const i32) as *const c_void,
                c_ptr,
                CUDA_R_32I,
                n,
                CUBLAS_COMPUTE_32I,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            );
            if rc != CUBLAS_STATUS_SUCCESS {
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!(
                        "cublasGemmEx(INT8, m={m}, n={n}, k={k}) failed with status {rc}"
                    ),
                });
            }
        }
        Ok(())
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            if let Some(api) = self.runtime.cublas.as_ref() {
                let _ = unsafe { (api.destroy)(self.raw) };
            }
        }
    }
}

