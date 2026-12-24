//! Read-only live hardware & runtime self-check (`sm75-rt doctor [--json]`).
//!
//! Probes:
//! - GPU count, names, SM architecture (warning on non-`sm_75`), and VRAM via `CudaRuntime::new_real()`.
//! - PCIe P2P silicon UVA/Peer R/W verification via `sm75_cuda::p2p::probe_p2p_silicon_rw`.
//! - Idle P8 clocks/power & ECC error counters via `nvidia-smi` (graceful fallback when unavailable).
//! - Real mapped paths & ABI versions of `libvllm_sm75_aot.so`, `libhumming_sm75_aot.so`, and
//!   `libnccl.so.2` via `/proc/self/maps` plus runtime loader handles.

use clap::Args;
use sm75_cuda::p2p::{probe_p2p_silicon_rw, P2pTopologyMatrix};
use sm75_cuda::{CudaBackend, CudaRuntime};
use std::collections::BTreeMap;
use std::process::{Command, ExitCode};
use std::sync::Arc;

/// Default 64-bit canary pattern mirrored from `sm75_aot_sys::types::SM75_P2P_UVA_CANARY_DEFAULT_PATTERN`.
const P2P_UVA_CANARY_PATTERN: u64 = 0x5A3C_96A5_7E1D_C33Cu64;

#[derive(Debug, Clone, Args)]
pub struct DoctorArgs {
    /// Emit structured JSON report to stdout.
    #[arg(long, default_value_t = false)]
    pub json: bool,

    /// Skip the 256 B PCIe P2P silicon R/W probe (strictly zero CUDA allocations).
    #[arg(long, default_value_t = false)]
    pub skip_p2p: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NvidiaSmiGpuRow {
    pub index: i32,
    pub name: String,
    pub pstate: Option<String>,
    pub clock_sm_mhz: Option<u32>,
    pub clock_mem_mhz: Option<u32>,
    pub power_draw_w: Option<f64>,
    pub mem_used_mib: Option<u64>,
    pub mem_total_mib: Option<u64>,
    pub ecc_corrected_volatile: Option<u64>,
    pub ecc_uncorrected_volatile: Option<u64>,
    pub ecc_mode: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MappedLibInfo {
    pub needle: String,
    pub path: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct P2pPairProbe {
    pub src: i32,
    pub dst: i32,
    pub can_access_peer: bool,
    pub silicon_verified: bool,
    pub silicon_rw_ok: Option<bool>,
    pub bar1_uva_canary_ok: Option<bool>,
    pub error: Option<String>,
}

/// Parsed PCIe interconnect matrix and NUMA affinity from `nvidia-smi topo -m`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NvidiaSmiTopoMatrix {
    pub gpu_ids: Vec<i32>,
    pub links: Vec<Vec<String>>,
    pub numa_affinity: BTreeMap<i32, Option<String>>,
    /// Unique undirected pairs `(src, dst, link)` crossing a root complex (`NODE`/`SYS`/`PHB`).
    pub cross_rc_pairs: Vec<(i32, i32, String)>,
}

fn split_topo_cols(line: &str) -> Vec<&str> {
    if line.contains('\t') {
        line.split('\t').map(str::trim).collect()
    } else {
        line.split_whitespace().collect()
    }
}

/// Parse `nvidia-smi topo -m` output into a structured PCIe interconnect matrix & NUMA map.
pub fn parse_nvidia_smi_topo_matrix(stdout: &str) -> NvidiaSmiTopoMatrix {
    let mut out = NvidiaSmiTopoMatrix::default();
    let mut header_cols: Vec<String> = Vec::new();
    let mut gpu_col_indices: Vec<(usize, i32)> = Vec::new();
    let mut numa_col_idx: Option<usize> = None;

    for raw_line in stdout.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            if !out.gpu_ids.is_empty() {
                break;
            }
            continue;
        }
        if trimmed.starts_with("Legend:") {
            break;
        }
        let cols = split_topo_cols(raw_line);
        if header_cols.is_empty() {
            let found_gpus: Vec<(usize, i32)> = cols
                .iter()
                .enumerate()
                .filter_map(|(idx, c)| {
                    let id_str = c.strip_prefix("GPU")?;
                    id_str.parse::<i32>().ok().map(|id| (idx, id))
                })
                .collect();
            if !found_gpus.is_empty() {
                header_cols = cols.iter().map(|s| s.to_string()).collect();
                gpu_col_indices = found_gpus;
                numa_col_idx = header_cols
                    .iter()
                    .position(|h| h.eq_ignore_ascii_case("NUMA Affinity"));
            }
            continue;
        }
        // Data rows start with `GPU<N>`.
        let Some(first) = cols.first().map(|s| s.trim()) else {
            continue;
        };
        let Some(row_gpu_id) = first.strip_prefix("GPU").and_then(|s| s.parse::<i32>().ok()) else {
            if !out.gpu_ids.is_empty() {
                break;
            }
            continue;
        };
        // In tab-separated output with a leading empty header cell, `cols` indices align directly.
        // In whitespace-split output, header drops the leading empty cell so row values shift by +1.
        let shift = if cols.len() == header_cols.len() { 0 } else { 1 };
        let mut row_links = Vec::with_capacity(gpu_col_indices.len());
        for &(col_idx, _) in &gpu_col_indices {
            let val = cols
                .get(col_idx + shift)
                .map(|s| s.trim().to_string())
                .unwrap_or_default();
            row_links.push(val);
        }
        let numa = numa_col_idx.and_then(|idx| cols.get(idx + shift).and_then(|s| parse_opt_str(s)));
        out.gpu_ids.push(row_gpu_id);
        out.links.push(row_links);
        out.numa_affinity.insert(row_gpu_id, numa);
    }

    for i in 0..out.gpu_ids.len() {
        for j in (i + 1)..out.gpu_ids.len() {
            if let Some(link) = out.links.get(i).and_then(|r| r.get(j)) {
                let upper = link.to_ascii_uppercase();
                if matches!(upper.as_str(), "NODE" | "SYS" | "PHB") {
                    out.cross_rc_pairs
                        .push((out.gpu_ids[i], out.gpu_ids[j], upper));
                }
            }
        }
    }
    out
}

fn query_nvidia_smi_topo() -> (Option<NvidiaSmiTopoMatrix>, Option<String>) {
    let out = Command::new("nvidia-smi").args(["topo", "-m"]).output();
    match out {
        Ok(res) if res.status.success() => {
            let stdout = String::from_utf8_lossy(&res.stdout);
            let mat = parse_nvidia_smi_topo_matrix(&stdout);
            if mat.gpu_ids.is_empty() {
                (None, Some("nvidia-smi topo -m returned no GPU rows".to_string()))
            } else {
                (Some(mat), None)
            }
        }
        Ok(res) => {
            let stderr = String::from_utf8_lossy(&res.stderr).trim().to_string();
            (
                None,
                Some(format!("nvidia-smi topo -m exited with {}: {stderr}", res.status)),
            )
        }
        Err(e) => (None, Some(format!("nvidia-smi topo -m unavailable: {e}"))),
    }
}

/// Evaluate critical hardware/runtime faults that must trigger non-zero `ExitCode::FAILURE`.
pub fn evaluate_critical_faults(
    cuda_available: bool,
    aot_loaded: bool,
    p2p_rw_failed_pairs: &[(i32, i32)],
    ecc_uncorrected_gpus: &[(i32, u64)],
) -> Vec<String> {
    evaluate_critical_faults_with_canary(
        cuda_available,
        aot_loaded,
        p2p_rw_failed_pairs,
        &[],
        ecc_uncorrected_gpus,
    )
}

/// Evaluate critical faults including SM-initiated BAR1 UVA canary failures.
pub fn evaluate_critical_faults_with_canary(
    cuda_available: bool,
    aot_loaded: bool,
    p2p_rw_failed_pairs: &[(i32, i32)],
    bar1_canary_failed_pairs: &[(i32, i32)],
    ecc_uncorrected_gpus: &[(i32, u64)],
) -> Vec<String> {
    let mut faults = Vec::new();
    if !cuda_available {
        faults.push("CUDA runtime unavailable".to_string());
    }
    if !aot_loaded {
        faults.push("libvllm_sm75_aot.so failed to load".to_string());
    }
    for &(src, dst) in p2p_rw_failed_pairs {
        faults.push(format!("P2P silicon R/W probe failed on GPU {src} -> {dst}"));
    }
    for &(src, dst) in bar1_canary_failed_pairs {
        faults.push(format!("BAR1 UVA canary failed on GPU {src} -> {dst}"));
    }
    for &(dev, count) in ecc_uncorrected_gpus {
        faults.push(format!(
            "GPU {dev} reports {count} uncorrected volatile ECC error(s)"
        ));
    }
    faults
}

/// Launch `sm75_p2p_sm_uva_canary` on `src_dev` writing directly to an 8-byte UVA allocation
/// on `dst_dev`, synchronize, read back on `dst_dev`, and always clean up peer access & error state.
fn run_bar1_uva_canary(
    rt: &Arc<CudaRuntime>,
    aot: &sm75_models::Sm75AotLibrary,
    src_dev: i32,
    dst_dev: i32,
    pattern: u64,
) -> Result<bool, String> {
    rt.set_device(dst_dev).map_err(|e| e.to_string())?;
    let mut dst_buf = rt.alloc_device(8).map_err(|e| e.to_string())?;
    let zero = [0u8; 8];
    dst_buf.copy_from_host(&zero).map_err(|e| e.to_string())?;
    let remote_ptr = dst_buf.raw_mut_ptr() as *mut u64;

    if let Err(e) = rt.set_device(src_dev) {
        let _ = rt.set_device(dst_dev);
        let _ = rt.clear_last_error();
        return Err(e.to_string());
    }
    if let Err(e) = rt.enable_peer_access(src_dev, dst_dev) {
        let _ = rt.set_device(dst_dev);
        let _ = rt.clear_last_error();
        return Err(e.to_string());
    }
    let launch_res = (|| -> Result<(), String> {
        let stream = rt.create_stream().map_err(|e| e.to_string())?;
        // SAFETY: `remote_ptr` points to an 8-byte aligned UVA device allocation on `dst_dev`
        // with peer access enabled from `src_dev`, and `stream` belongs to `src_dev`.
        unsafe { aot.p2p_sm_uva_canary(remote_ptr, pattern, stream.raw()) }
            .map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
        Ok(())
    })();
    rt.disable_peer_access(src_dev, dst_dev);
    let _ = rt.set_device(dst_dev);
    launch_res?;

    let mut readback = [0u8; 8];
    dst_buf.copy_to_host(&mut readback).map_err(|e| e.to_string())?;
    let _ = rt.clear_last_error();
    Ok(u64::from_le_bytes(readback) == pattern)
}

fn parse_opt_u64(raw: &str) -> Option<u64> {
    let t = raw.trim();
    if t.is_empty() || t.starts_with('[') || t.eq_ignore_ascii_case("N/A") {
        return None;
    }
    t.parse::<u64>().ok()
}

fn parse_opt_u32(raw: &str) -> Option<u32> {
    let t = raw.trim();
    if t.is_empty() || t.starts_with('[') || t.eq_ignore_ascii_case("N/A") {
        return None;
    }
    t.parse::<u32>().ok()
}

fn parse_opt_f64(raw: &str) -> Option<f64> {
    let t = raw.trim();
    if t.is_empty() || t.starts_with('[') || t.eq_ignore_ascii_case("N/A") {
        return None;
    }
    t.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_opt_str(raw: &str) -> Option<String> {
    let t = raw.trim();
    if t.is_empty() || t.starts_with('[') || t.eq_ignore_ascii_case("N/A") {
        None
    } else {
        Some(t.to_string())
    }
}

/// Parse CSV output from `nvidia-smi --query-gpu=... --format=csv,noheader,nounits`.
pub fn parse_nvidia_smi_csv(stdout: &str) -> Vec<NvidiaSmiGpuRow> {
    let mut rows = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').collect();
        if cols.len() < 8 {
            continue;
        }
        let Some(index) = cols[0].trim().parse::<i32>().ok() else {
            continue;
        };
        let name = cols[1].trim().to_string();
        let pstate = parse_opt_str(cols[2]);
        let clock_sm_mhz = parse_opt_u32(cols[3]);
        let clock_mem_mhz = parse_opt_u32(cols[4]);
        let power_draw_w = parse_opt_f64(cols[5]);
        let mem_used_mib = parse_opt_u64(cols[6]);
        let mem_total_mib = parse_opt_u64(cols[7]);
        let ecc_corrected_volatile = cols.get(8).and_then(|s| parse_opt_u64(s));
        let ecc_uncorrected_volatile = cols.get(9).and_then(|s| parse_opt_u64(s));
        let ecc_mode = cols.get(10).and_then(|s| parse_opt_str(s));
        rows.push(NvidiaSmiGpuRow {
            index,
            name,
            pstate,
            clock_sm_mhz,
            clock_mem_mhz,
            power_draw_w,
            mem_used_mib,
            mem_total_mib,
            ecc_corrected_volatile,
            ecc_uncorrected_volatile,
            ecc_mode,
        });
    }
    rows
}

fn query_nvidia_smi() -> (Vec<NvidiaSmiGpuRow>, Option<String>) {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,pstate,clocks.sm,clocks.mem,power.draw,memory.used,memory.total,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,ecc.mode.current",
            "--format=csv,noheader,nounits",
        ])
        .output();
    match out {
        Ok(res) if res.status.success() => {
            let stdout = String::from_utf8_lossy(&res.stdout);
            (parse_nvidia_smi_csv(&stdout), None)
        }
        Ok(res) => {
            let stderr = String::from_utf8_lossy(&res.stderr).trim().to_string();
            (
                Vec::new(),
                Some(format!("nvidia-smi exited with {}: {stderr}", res.status)),
            )
        }
        Err(e) => (Vec::new(), Some(format!("nvidia-smi unavailable: {e}"))),
    }
}

/// Extract unique real mapped paths for target shared libraries from `/proc/self/maps` text.
pub fn parse_proc_maps_libs(maps_text: &str, targets: &[&str]) -> Vec<MappedLibInfo> {
    let mut found: BTreeMap<String, String> = BTreeMap::new();
    for line in maps_text.lines() {
        let mut parts = line.split_whitespace();
        let _addr = parts.next();
        let _perms = parts.next();
        let _offset = parts.next();
        let _dev = parts.next();
        let _inode = parts.next();
        let Some(path) = parts.next() else {
            continue;
        };
        if path.starts_with('[') || !path.starts_with('/') {
            continue;
        }
        let lower = path.to_ascii_lowercase();
        for &needle in targets {
            let needle_lower = needle.to_ascii_lowercase();
            if lower.contains(&needle_lower) && !found.contains_key(needle) {
                found.insert(needle.to_string(), path.to_string());
            }
        }
    }
    targets
        .iter()
        .filter_map(|&t| {
            found.get(t).map(|path| MappedLibInfo {
                needle: t.to_string(),
                path: path.clone(),
            })
        })
        .collect()
}

fn read_proc_self_maps_libs() -> (bool, Vec<MappedLibInfo>) {
    let targets = [
        "libvllm_sm75_aot.so",
        "libhumming_sm75_aot.so",
        "libnccl.so.2",
    ];
    match std::fs::read_to_string("/proc/self/maps") {
        Ok(text) => (true, parse_proc_maps_libs(&text, &targets)),
        Err(_) => (false, Vec::new()),
    }
}

pub fn run_doctor(args: &DoctorArgs) -> ExitCode {
    let mut warnings: Vec<String> = Vec::new();
    let mut gpu_entries: Vec<serde_json::Value> = Vec::new();
    let mut p2p_pairs: Vec<serde_json::Value> = Vec::new();
    let mut p2p_rw_failed_pairs: Vec<(i32, i32)> = Vec::new();
    let mut bar1_canary_failed_pairs: Vec<(i32, i32)> = Vec::new();
    let mut bar1_canary_passed_cnt: usize = 0;
    let mut ecc_uncorrected_gpus: Vec<(i32, u64)> = Vec::new();
    let mut peer_access_map: BTreeMap<(i32, i32), bool> = BTreeMap::new();

    // Keep CUDA and AOT library handles alive so `/proc/self/maps` reflects loaded `.so` paths.
    let cuda_rt = CudaRuntime::new_real().ok();
    let (aot_lib, aot_load_err) = match sm75_models::try_load_aot_library() {
        Ok(lib) => (Some(lib), None),
        Err(e) => (None, Some(e.to_string())),
    };

    let (smi_rows, smi_err) = query_nvidia_smi();
    let (topo_matrix, topo_err) = query_nvidia_smi_topo();
    let smi_by_idx: BTreeMap<i32, &NvidiaSmiGpuRow> =
        smi_rows.iter().map(|r| (r.index, r)).collect();

    let (cuda_available, cuda_backend, driver_version, has_cublas, has_cublas_lt, has_nccl, device_count) =
        match cuda_rt.as_ref() {
            Some(rt) => {
                let real = rt.backend() == CudaBackend::RealCuda;
                if !real {
                    warnings.push("CUDA runtime resolved to MockCpu backend".to_string());
                }
                (
                    real,
                    format!("{:?}", rt.backend()),
                    rt.driver_version(),
                    rt.has_cublas(),
                    rt.has_cublas_lt(),
                    rt.has_nccl(),
                    rt.device_count(),
                )
            }
            None => {
                warnings.push("CUDA runtime unavailable on this host (CPU-only mode)".to_string());
                (false, "Unavailable".to_string(), None, false, false, false, 0)
            }
        };

    if let Some(ref rt) = cuda_rt {
        if rt.backend() == CudaBackend::RealCuda {
            for dev in rt.devices() {
                let is_sm75 = dev.major == 7 && dev.minor == 5;
                if !is_sm75 {
                    warnings.push(format!(
                        "GPU {} ({}) is compute capability {}.{} (expected sm_75 / 7.5)",
                        dev.device_id, dev.name, dev.major, dev.minor
                    ));
                }
                let (free_b, total_b) = rt
                    .mem_get_info(dev.device_id)
                    .unwrap_or((0, dev.total_global_mem_bytes));
                let smi = smi_by_idx.get(&dev.device_id).copied();
                if let Some(s) = smi {
                    if let Some(ref ps) = s.pstate {
                        if ps != "P8" {
                            warnings.push(format!(
                                "GPU {} is in {ps} (expected idle P8 when no workload is active)",
                                dev.device_id
                            ));
                        }
                    }
                    if let Some(unc) = s.ecc_uncorrected_volatile {
                        if unc > 0 {
                            ecc_uncorrected_gpus.push((dev.device_id, unc));
                            warnings.push(format!(
                                "GPU {} reports {unc} uncorrected volatile ECC error(s)",
                                dev.device_id
                            ));
                        }
                    }
                    if let Some(cor) = s.ecc_corrected_volatile {
                        if cor > 0 {
                            warnings.push(format!(
                                "GPU {} reports {cor} corrected volatile ECC error(s)",
                                dev.device_id
                            ));
                        }
                    }
                }
                gpu_entries.push(serde_json::json!({
                    "device_id": dev.device_id,
                    "name": dev.name,
                    "sm_arch": format!("sm_{}{}", dev.major, dev.minor),
                    "is_sm75": is_sm75,
                    "sm_count": dev.multi_processor_count,
                    "vram_total_bytes": total_b,
                    "vram_free_bytes": free_b,
                    "vram_total_mib": total_b / (1024 * 1024),
                    "vram_free_mib": free_b / (1024 * 1024),
                    "pstate": smi.and_then(|s| s.pstate.clone()),
                    "clock_sm_mhz": smi.and_then(|s| s.clock_sm_mhz),
                    "clock_mem_mhz": smi.and_then(|s| s.clock_mem_mhz),
                    "power_draw_w": smi.and_then(|s| s.power_draw_w),
                    "ecc_mode": smi.and_then(|s| s.ecc_mode.clone()),
                    "ecc_corrected_volatile": smi.and_then(|s| s.ecc_corrected_volatile),
                    "ecc_uncorrected_volatile": smi.and_then(|s| s.ecc_uncorrected_volatile),
                }));
            }

            let aot_has_canary = aot_lib
                .as_ref()
                .is_some_and(|lib| lib.has_p2p_sm_uva_canary());
            if device_count >= 2 && !args.skip_p2p {
                let all_dev_ids: Vec<i32> = (0..device_count as i32).collect();
                let probed_mat = P2pTopologyMatrix::probe(rt, &all_dev_ids).ok();
                for src in 0..device_count {
                    for dst in 0..device_count {
                        if src == dst {
                            continue;
                        }
                        let src_i = src as i32;
                        let dst_i = dst as i32;
                        let can_access = rt.can_access_peer(src_i, dst_i).unwrap_or(false);
                        let silicon_verified = probed_mat
                            .as_ref()
                            .is_some_and(|m| m.is_silicon_verified(src, dst));
                        peer_access_map.insert((src_i, dst_i), can_access);
                        let (silicon_rw_ok, mut err) = if can_access {
                            match probe_p2p_silicon_rw(src, dst) {
                                Ok(ok) => {
                                    if !ok {
                                        p2p_rw_failed_pairs.push((src_i, dst_i));
                                        warnings.push(format!(
                                            "P2P silicon R/W probe failed for GPU {src_i} -> {dst_i} despite cudaDeviceCanAccessPeer=1"
                                        ));
                                    }
                                    (Some(ok), None)
                                }
                                Err(e) => {
                                    p2p_rw_failed_pairs.push((src_i, dst_i));
                                    warnings.push(format!(
                                        "P2P silicon R/W probe error for GPU {src_i} -> {dst_i}: {e}"
                                    ));
                                    (Some(false), Some(e.to_string()))
                                }
                            }
                        } else {
                            (None, None)
                        };
                        let bar1_uva_canary_ok = if can_access
                            && silicon_rw_ok == Some(true)
                            && aot_has_canary
                        {
                            if let Some(ref aot) = aot_lib {
                                match run_bar1_uva_canary(
                                    rt,
                                    aot,
                                    src_i,
                                    dst_i,
                                    P2P_UVA_CANARY_PATTERN,
                                ) {
                                    Ok(true) => {
                                        bar1_canary_passed_cnt += 1;
                                        Some(true)
                                    }
                                    Ok(false) => {
                                        bar1_canary_failed_pairs.push((src_i, dst_i));
                                        let msg = format!(
                                            "BAR1 UVA canary pattern mismatch for GPU {src_i} -> {dst_i}"
                                        );
                                        warnings.push(msg.clone());
                                        if err.is_none() {
                                            err = Some(msg);
                                        }
                                        Some(false)
                                    }
                                    Err(e) => {
                                        bar1_canary_failed_pairs.push((src_i, dst_i));
                                        let msg = format!(
                                            "BAR1 UVA canary error for GPU {src_i} -> {dst_i}: {e}"
                                        );
                                        warnings.push(msg.clone());
                                        if err.is_none() {
                                            err = Some(msg);
                                        }
                                        Some(false)
                                    }
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let pair = P2pPairProbe {
                            src: src_i,
                            dst: dst_i,
                            can_access_peer: can_access,
                            silicon_verified,
                            silicon_rw_ok,
                            bar1_uva_canary_ok,
                            error: err,
                        };
                        p2p_pairs.push(serde_json::json!({
                            "src": pair.src,
                            "dst": pair.dst,
                            "can_access_peer": pair.can_access_peer,
                            "silicon_verified": pair.silicon_verified,
                            "silicon_rw_ok": pair.silicon_rw_ok,
                            "bar1_uva_canary_ok": pair.bar1_uva_canary_ok,
                            "error": pair.error,
                        }));
                    }
                }
            }
        }
    } else if !smi_rows.is_empty() {
        for s in &smi_rows {
            if let Some(ref ps) = s.pstate {
                if ps != "P8" {
                    warnings.push(format!(
                        "GPU {} ({}) is in {ps} (expected idle P8 when idle)",
                        s.index, s.name
                    ));
                }
            }
            if let Some(unc) = s.ecc_uncorrected_volatile {
                if unc > 0 {
                    ecc_uncorrected_gpus.push((s.index, unc));
                    warnings.push(format!(
                        "GPU {} reports {unc} uncorrected volatile ECC error(s)",
                        s.index
                    ));
                }
            }
            gpu_entries.push(serde_json::json!({
                "device_id": s.index,
                "name": s.name,
                "sm_arch": serde_json::Value::Null,
                "is_sm75": serde_json::Value::Null,
                "vram_total_mib": s.mem_total_mib,
                "vram_free_mib": match (s.mem_total_mib, s.mem_used_mib) {
                    (Some(t), Some(u)) => Some(t.saturating_sub(u)),
                    _ => None,
                },
                "pstate": s.pstate,
                "clock_sm_mhz": s.clock_sm_mhz,
                "clock_mem_mhz": s.clock_mem_mhz,
                "power_draw_w": s.power_draw_w,
                "ecc_mode": s.ecc_mode,
                "ecc_corrected_volatile": s.ecc_corrected_volatile,
                "ecc_uncorrected_volatile": s.ecc_uncorrected_volatile,
            }));
        }
    }

    let (proc_maps_available, mapped_libs) = read_proc_self_maps_libs();
    let mapped_json: Vec<serde_json::Value> = mapped_libs
        .iter()
        .map(|m| serde_json::json!({ "name": m.needle, "path": m.path }))
        .collect();

    let aot_info = match aot_lib.as_ref() {
        Some(aot) => {
            let humming_kernels = aot.humming_registered_kernel_count().ok();
            serde_json::json!({
                "loaded": true,
                "path": aot.loaded_path().display().to_string(),
                "abi_version": aot.abi_version(),
                "humming_lib_path": aot.humming_lib_path().map(|p| p.display().to_string()),
                "humming_registered_kernels": humming_kernels,
                "has_humming_int8_gemm": aot.has_humming_int8_gemm(),
                "humming_int8_registered_kernels": aot.humming_int8_registered_kernel_count(),
                "error": serde_json::Value::Null,
            })
        }
        None => {
            warnings.push("libvllm_sm75_aot.so could not be loaded".to_string());
            serde_json::json!({
                "loaded": false,
                "path": serde_json::Value::Null,
                "abi_version": serde_json::Value::Null,
                "humming_lib_path": serde_json::Value::Null,
                "humming_registered_kernels": serde_json::Value::Null,
                "has_humming_int8_gemm": false,
                "humming_int8_registered_kernels": 0,
                "error": aot_load_err,
            })
        }
    };

    if cuda_available && !has_nccl {
        warnings.push("libnccl.so.2 is not loaded".to_string());
    }

    let cuda_module_loading = std::env::var("CUDA_MODULE_LOADING").ok();
    if cuda_module_loading.as_deref() != Some("EAGER") {
        warnings.push(format!(
            "CUDA_MODULE_LOADING={:?} (expected \"EAGER\" to prevent #2032 RWLock TP deadlock)",
            cuda_module_loading
        ));
    }

    let mut non_p2p_cross_rc_pairs: Vec<serde_json::Value> = Vec::new();
    let topo_json = if let Some(ref mat) = topo_matrix {
        for &(src, dst, ref link) in &mat.cross_rc_pairs {
            let p2p_fwd = peer_access_map.get(&(src, dst)).copied();
            let p2p_rev = peer_access_map.get(&(dst, src)).copied();
            let has_bidir_p2p = p2p_fwd == Some(true) && p2p_rev == Some(true);
            if !has_bidir_p2p {
                warnings.push(format!(
                    "Non-P2P cross-RC GPU pair ({src}, {dst}) link={link} (p2p={p2p_fwd:?}/{p2p_rev:?}); expect slower NCCL SHM/Socket fallback"
                ));
                non_p2p_cross_rc_pairs.push(serde_json::json!({
                    "src": src,
                    "dst": dst,
                    "link": link,
                    "can_access_peer_fwd": p2p_fwd,
                    "can_access_peer_rev": p2p_rev,
                }));
            }
        }
        serde_json::json!({
            "available": true,
            "gpu_ids": mat.gpu_ids,
            "links": mat.links,
            "numa_affinity": mat.numa_affinity.iter().map(|(k, v)| (k.to_string(), v.clone())).collect::<BTreeMap<_, _>>(),
            "cross_rc_pairs": mat.cross_rc_pairs.iter().map(|(s, d, l)| serde_json::json!({"src": s, "dst": d, "link": l})).collect::<Vec<_>>(),
            "non_p2p_cross_rc_pairs": non_p2p_cross_rc_pairs,
            "error": serde_json::Value::Null,
        })
    } else {
        serde_json::json!({
            "available": false,
            "error": topo_err,
        })
    };

    let aot_has_canary = aot_lib
        .as_ref()
        .is_some_and(|lib| lib.has_p2p_sm_uva_canary());
    let p2p_peer_cnt = p2p_pairs
        .iter()
        .filter(|p| p["can_access_peer"].as_bool() == Some(true))
        .count();
    let bar1_status = if args.skip_p2p || !cuda_available || device_count < 2 {
        "unavailable"
    } else if !bar1_canary_failed_pairs.is_empty() {
        "failed"
    } else if !p2p_rw_failed_pairs.is_empty() {
        "p2p_rw_failed"
    } else if aot_has_canary && bar1_canary_passed_cnt > 0 {
        "passed"
    } else if p2p_peer_cnt > 0 {
        "covered_by_p2p_silicon_rw"
    } else {
        "unavailable"
    };
    let bar1_uva_canary = serde_json::json!({
        "dedicated_probe_available": aot_has_canary,
        "status": bar1_status,
        "canary_pairs_passed": bar1_canary_passed_cnt,
        "canary_pairs_failed": bar1_canary_failed_pairs.len(),
        "p2p_peer_pairs_verified": p2p_peer_cnt.saturating_sub(p2p_rw_failed_pairs.len()),
        "p2p_peer_pairs_failed": p2p_rw_failed_pairs.len(),
    });

    let critical_faults = evaluate_critical_faults_with_canary(
        cuda_available,
        aot_lib.is_some(),
        &p2p_rw_failed_pairs,
        &bar1_canary_failed_pairs,
        &ecc_uncorrected_gpus,
    );
    let healthy = critical_faults.is_empty();

    let report = serde_json::json!({
        "command": "doctor",
        "healthy": healthy,
        "critical_faults": critical_faults,
        "cuda_available": cuda_available,
        "cuda_backend": cuda_backend,
        "driver_version": driver_version,
        "has_cublas": has_cublas,
        "has_cublas_lt": has_cublas_lt,
        "has_nccl": has_nccl,
        "device_count": device_count,
        "gpus": gpu_entries,
        "pcie_topology": topo_json,
        "bar1_uva_canary": bar1_uva_canary,
        "p2p_silicon_probe_skipped": args.skip_p2p,
        "p2p_pairs": p2p_pairs,
        "nvidia_smi_error": smi_err,
        "aot_library": aot_info,
        "proc_self_maps_available": proc_maps_available,
        "mapped_libraries": mapped_json,
        "env": {
            "CUDA_MODULE_LOADING": cuda_module_loading,
            "SM75_VISION": std::env::var("SM75_VISION").ok(),
            "vision_enabled": sm75_core::parse_vision_env(),
            "SM75_PACK_CACHE_DIR": std::env::var("SM75_PACK_CACHE_DIR").ok(),
        },
        "warnings": warnings,
    });

    // Release library handles explicitly after inspecting `/proc/self/maps`.
    drop(aot_lib);
    drop(cuda_rt);

    if args.json {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("failed to serialize doctor JSON: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        println!(
            "sm75-rt doctor: cuda={} backend={} devices={} nccl={} cublas_lt={}",
            cuda_available, cuda_backend, device_count, has_nccl, has_cublas_lt
        );
        for g in report["gpus"].as_array().into_iter().flatten() {
            println!(
                "  GPU {}: {} arch={} total={}MiB free={}MiB pstate={} sm={}MHz mem={}MHz ecc_unc={}",
                g["device_id"],
                g["name"].as_str().unwrap_or("unknown"),
                g["sm_arch"].as_str().unwrap_or("?"),
                g["vram_total_mib"].as_u64().unwrap_or(0),
                g["vram_free_mib"].as_u64().unwrap_or(0),
                g["pstate"].as_str().unwrap_or("?"),
                g["clock_sm_mhz"].as_u64().map(|v| v.to_string()).unwrap_or_else(|| "?".to_string()),
                g["clock_mem_mhz"].as_u64().map(|v| v.to_string()).unwrap_or_else(|| "?".to_string()),
                g["ecc_uncorrected_volatile"]
                    .as_u64()
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "?".to_string()),
            );
        }
        if !p2p_pairs.is_empty() {
            let ok_cnt = p2p_pairs
                .iter()
                .filter(|p| p["silicon_rw_ok"].as_bool() == Some(true))
                .count();
            let peer_cnt = p2p_pairs
                .iter()
                .filter(|p| p["can_access_peer"].as_bool() == Some(true))
                .count();
            println!("  P2P silicon probe: {ok_cnt}/{peer_cnt} peer-capable directed pairs passed");
        }
        println!(
            "  AOT: loaded={} abi={:?} path={} humming={}",
            report["aot_library"]["loaded"],
            report["aot_library"]["abi_version"].as_i64(),
            report["aot_library"]["path"].as_str().unwrap_or("none"),
            report["aot_library"]["humming_lib_path"].as_str().unwrap_or("none"),
        );
        if proc_maps_available {
            for lib in &mapped_libs {
                println!("  /proc/self/maps {}: {}", lib.needle, lib.path);
            }
        }
        for w in &warnings {
            println!("  WARN: {w}");
        }
        for f in &critical_faults {
            println!("  FAULT: {f}");
        }
    }

    if healthy {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvidia_smi_csv_with_na_and_ecc_fields() {
        let csv = "\
0, Tesla T10, P8, 300, 405, 11.20, 0, 16384, 0, 0, Enabled
1, Tesla T10, P0, 1590, 5000, 118.4, 4096, 16384, [N/A], [Not Supported], Disabled
";
        let rows = parse_nvidia_smi_csv(csv);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].index, 0);
        assert_eq!(rows[0].pstate.as_deref(), Some("P8"));
        assert_eq!(rows[0].clock_sm_mhz, Some(300));
        assert_eq!(rows[0].power_draw_w, Some(11.2));
        assert_eq!(rows[0].ecc_uncorrected_volatile, Some(0));
        assert_eq!(rows[0].ecc_mode.as_deref(), Some("Enabled"));

        assert_eq!(rows[1].index, 1);
        assert_eq!(rows[1].pstate.as_deref(), Some("P0"));
        assert_eq!(rows[1].ecc_corrected_volatile, None);
        assert_eq!(rows[1].ecc_uncorrected_volatile, None);
        assert_eq!(rows[1].ecc_mode.as_deref(), Some("Disabled"));
    }

    #[test]
    fn parses_proc_self_maps_for_real_aot_humming_and_nccl_paths() {
        let maps = "\
7f1000000000-7f1000100000 r-xp 00000000 08:01 12345 /opt/sm75-rt/lib/libvllm_sm75_aot.so
7f1000200000-7f1000300000 r--p 00100000 08:01 12345 /opt/sm75-rt/lib/libvllm_sm75_aot.so
7f1001000000-7f1001100000 r-xp 00000000 08:01 12346 /opt/sm75-rt/lib/libhumming_sm75_aot.so
7f1002000000-7f1002100000 r-xp 00000000 08:01 12347 /usr/lib/x86_64-linux-gnu/libnccl.so.2.21.5
7fff00000000-7fff00021000 rw-p 00000000 00:00 0 [stack]
";
        let libs = parse_proc_maps_libs(
            maps,
            &[
                "libvllm_sm75_aot.so",
                "libhumming_sm75_aot.so",
                "libnccl.so.2",
            ],
        );
        assert_eq!(libs.len(), 3);
        assert_eq!(libs[0].path, "/opt/sm75-rt/lib/libvllm_sm75_aot.so");
        assert_eq!(libs[1].path, "/opt/sm75-rt/lib/libhumming_sm75_aot.so");
        assert_eq!(libs[2].path, "/usr/lib/x86_64-linux-gnu/libnccl.so.2.21.5");
    }

    #[test]
    fn parses_nvidia_smi_topo_matrix_and_evaluates_critical_faults() {
        let topo = "\
\tGPU0\tGPU1\tGPU2\tGPU3\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID
GPU0\t X \tPIX\tSYS\tSYS\t0-15\t0\tN/A
GPU1\tPIX\t X \tSYS\tSYS\t0-15\t0\tN/A
GPU2\tSYS\tSYS\t X \tPIX\t16-31\t1\tN/A
GPU3\tSYS\tSYS\tPIX\t X \t16-31\t1\tN/A

Legend:
  X = Self
";
        let mat = parse_nvidia_smi_topo_matrix(topo);
        assert_eq!(mat.gpu_ids, vec![0, 1, 2, 3]);
        assert_eq!(mat.links[0][1], "PIX");
        assert_eq!(mat.links[0][2], "SYS");
        assert_eq!(mat.numa_affinity.get(&0).unwrap().as_deref(), Some("0"));
        assert_eq!(mat.numa_affinity.get(&2).unwrap().as_deref(), Some("1"));
        assert_eq!(mat.cross_rc_pairs.len(), 4);
        assert!(mat.cross_rc_pairs.contains(&(0, 2, "SYS".to_string())));

        assert!(evaluate_critical_faults(true, true, &[], &[]).is_empty());
        let faults = evaluate_critical_faults(false, false, &[(0, 1)], &[(2, 3)]);
        assert_eq!(faults.len(), 4);
        let canary_faults =
            evaluate_critical_faults_with_canary(true, true, &[], &[(0, 2)], &[]);
        assert_eq!(canary_faults.len(), 1);
        assert!(canary_faults[0].contains("BAR1 UVA canary"));
    }
}
