use super::*;
use super::cublas::CublasLtGemmKey;

#[test]
fn cuda_module_loading_defaults_eager_and_respects_user_override() {
    let mut captured: Option<(String, String)> = None;
    let applied = apply_cuda_module_loading_eager_with(
        |_| None,
        |k, v| captured = Some((k.to_string(), v.to_string())),
    );
    assert!(applied);
    assert_eq!(
        captured,
        Some(("CUDA_MODULE_LOADING".to_string(), "EAGER".to_string()))
    );

    let mut empty_captured: Option<(String, String)> = None;
    let applied_empty = apply_cuda_module_loading_eager_with(
        |_| Some(OsString::new()),
        |k, v| empty_captured = Some((k.to_string(), v.to_string())),
    );
    assert!(applied_empty);
    assert_eq!(
        empty_captured,
        Some(("CUDA_MODULE_LOADING".to_string(), "EAGER".to_string()))
    );

    let mut override_captured: Option<(String, String)> = None;
    let applied_override = apply_cuda_module_loading_eager_with(
        |_| Some(OsString::from("LAZY")),
        |k, v| override_captured = Some((k.to_string(), v.to_string())),
    );
    assert!(!applied_override);
    assert!(override_captured.is_none());
}

#[test]
fn cublaslt_cache_key_and_alignment_bucketing() {
    assert_eq!(ptr_align_bucket(std::ptr::null()), 256);
    assert_eq!(ptr_align_bucket(0x1000 as *const c_void), 256);
    assert_eq!(ptr_align_bucket(0x1010 as *const c_void), 16);
    assert_eq!(ptr_align_bucket(0x1002 as *const c_void), 2);

    let k1 = CublasLtGemmKey::row_major_nt(
        4,
        2048,
        5120,
        1.0,
        0.0,
        0x1000 as *const c_void,
        0x2000 as *const c_void,
        0x3000 as *const c_void,
    );
    let k2 = CublasLtGemmKey::row_major_nt(
        4,
        2048,
        5120,
        1.0,
        1.0,
        0x1000 as *const c_void,
        0x2000 as *const c_void,
        0x3000 as *const c_void,
    );
    let k3 = CublasLtGemmKey::row_major_nt(
        4,
        2048,
        5120,
        1.0,
        0.0,
        0x1010 as *const c_void,
        0x2000 as *const c_void,
        0x3000 as *const c_void,
    );
    assert_ne!(k1, k2);
    assert_ne!(k1, k3);
    assert_eq!(k1.align_a, 256);
    assert_eq!(k3.align_a, 16);

    let k_i8 = CublasLtGemmKey::row_major_nt_i8(
        4,
        2048,
        5120,
        0x1000 as *const c_void,
        0x2000 as *const c_void,
        0x3000 as *const c_void,
    );
    assert_ne!(k1, k_i8);
    assert!(k_i8.is_i8_i32);
}

#[test]
fn mock_gemm_i8_row_major_nt_matches_exact_i32_reference() {
    let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
    let stream = rt.create_stream().unwrap();
    let cublas = rt.create_cublas().unwrap();

    // A[2, 4], B[3, 4] -> C[2, 3] = A @ B^T in i32
    let a_host: [i8; 8] = [1, -2, 3, -4, 5, 6, -7, 8];
    let b_host: [i8; 12] = [2, 0, -1, 3, -1, 4, 2, 1, 3, -3, 1, -2];
    let mut a_dev = rt.alloc_device(a_host.len()).unwrap();
    let mut b_dev = rt.alloc_device(b_host.len()).unwrap();
    let c_dev = rt.alloc_device(6 * std::mem::size_of::<i32>()).unwrap();
    a_dev
        .copy_from_host(unsafe {
            std::slice::from_raw_parts(a_host.as_ptr() as *const u8, a_host.len())
        })
        .unwrap();
    b_dev
        .copy_from_host(unsafe {
            std::slice::from_raw_parts(b_host.as_ptr() as *const u8, b_host.len())
        })
        .unwrap();

    unsafe {
        cublas
            .gemm_i8_row_major_nt(
                2,
                3,
                4,
                a_dev.device_addr(),
                b_dev.device_addr(),
                c_dev.device_addr(),
                &stream,
            )
            .unwrap();
    }
    let mut c_bytes = [0u8; 24];
    c_dev.copy_to_host(&mut c_bytes).unwrap();
    let c_out: Vec<i32> = c_bytes
        .chunks_exact(4)
        .map(|ch| i32::from_ne_bytes([ch[0], ch[1], ch[2], ch[3]]))
        .collect();
    // Row 0: [1*2 + (-2)*0 + 3*(-1) + (-4)*3 = -13, 1*(-1)+(-2)*4+3*2+(-4)*1 = -7, 1*3+(-2)*(-3)+3*1+(-4)*(-2) = 20]
    // Row 1: [5*2 + 6*0 + (-7)*(-1) + 8*3 = 41, 5*(-1)+6*4+(-7)*2+8*1 = 13, 5*3+6*(-3)+(-7)*1+8*(-2) = -26]
    assert_eq!(c_out, vec![-13, -7, 20, 41, 13, -26]);
}
