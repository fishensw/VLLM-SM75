//! Single authoritative host hardware, cgroup, NUMA, PCIe/NCCL policy, and runtime VRAM
//! overhead model (`VLLM-SM75-RT v0.2.2-beta7`).
//!
//! Reads real Linux `/proc` and `/sys` interfaces with safe non-Linux/container fallbacks,
//! eliminating hardcoded `1.15 GiB` VRAM overhead, raw `/proc/meminfo` cgroup blindspots,
//! VRAM-to-SM guesswork, and static `NCCL_P2P_LEVEL=SYS` hangs on dual-socket NUMA hosts.

use crate::config::ModelArch;
use crate::tuning::{floor_pow2_gpus, parse_cuda_visible_devices};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::Path;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;
const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;
const CGROUP_UNLIMITED_THRESHOLD: u64 = 1u64 << 55; // >= 32 PiB means "unlimited" in cgroup v1

/// Per-GPU hardware & PCIe/NUMA topology descriptor populated from real CUDA device
/// properties (`CudaRuntime::query_device_props`) + Linux sysfs `/sys/bus/pci/devices/<bdf>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDeviceTopology {
    pub device_id: i32,
    pub name: String,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub multi_processor_count: u32,
    pub total_vram_bytes: u64,
    pub pci_bdf: Option<String>,
    pub numa_node: Option<i32>,
    pub switch_parent: Option<String>,
}

impl GpuDeviceTopology {
    /// Construct a deterministic synthetic GPU descriptor for tests and offline planning.
    pub fn synthetic(
        device_id: i32,
        name: impl Into<String>,
        multi_processor_count: u32,
        total_vram_bytes: u64,
        numa_node: Option<i32>,
    ) -> Self {
        Self {
            device_id,
            name: name.into(),
            compute_major: 7,
            compute_minor: 5,
            multi_processor_count: multi_processor_count.max(1),
            total_vram_bytes,
            pci_bdf: Some(format!("0000:{:02x}:00.0", (device_id.max(0) as u32) + 1)),
            numa_node,
            switch_parent: None,
        }
    }

    #[inline]
    pub fn vram_gib(&self) -> f64 {
        (self.total_vram_bytes as f64) / GIB_F64
    }
}

/// Host & container cgroup memory summary (`min(MemTotal, cgroup_limit)`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CgroupMemoryInfo {
    pub host_mem_total_bytes: u64,
    pub cgroup_limit_bytes: Option<u64>,
    pub effective_ram_bytes: u64,
    /// `2` for cgroup v2, `1` for cgroup v1, `0` when uncapped or non-Linux.
    pub cgroup_version: u8,
}

impl Default for CgroupMemoryInfo {
    fn default() -> Self {
        Self {
            host_mem_total_bytes: 64 * GIB,
            cgroup_limit_bytes: None,
            effective_ram_bytes: 64 * GIB,
            cgroup_version: 0,
        }
    }
}

impl CgroupMemoryInfo {
    /// Parse `/proc/meminfo` `MemTotal` (in bytes).
    pub fn parse_proc_meminfo_total_bytes(raw: &str) -> Option<u64> {
        for line in raw.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
                return Some(kb.saturating_mul(1024));
            }
        }
        None
    }

    /// Parse cgroup v2 `/sys/fs/cgroup/memory.max` (`"max"` -> `None`).
    pub fn parse_cgroup_v2_memory_max(raw: &str) -> Option<u64> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("max") {
            return None;
        }
        let val = trimmed.parse::<u64>().ok()?;
        if val == 0 || val >= CGROUP_UNLIMITED_THRESHOLD {
            None
        } else {
            Some(val)
        }
    }

    /// Parse cgroup v1 `/sys/fs/cgroup/memory/memory.limit_in_bytes` (`>= 2^55` -> `None`).
    pub fn parse_cgroup_v1_memory_limit(raw: &str) -> Option<u64> {
        let trimmed = raw.trim();
        let val = trimmed.parse::<u64>().ok()?;
        if val == 0 || val >= CGROUP_UNLIMITED_THRESHOLD {
            None
        } else {
            Some(val)
        }
    }

    /// Build `CgroupMemoryInfo` from raw `/proc/meminfo`, cgroup v2, and cgroup v1 text.
    pub fn from_raw(
        proc_meminfo: Option<&str>,
        cgroup_v2_max: Option<&str>,
        cgroup_v1_limit: Option<&str>,
    ) -> Self {
        let host_mem_total_bytes = proc_meminfo
            .and_then(Self::parse_proc_meminfo_total_bytes)
            .unwrap_or(64 * GIB);

        if let Some(v2_bytes) = cgroup_v2_max.and_then(Self::parse_cgroup_v2_memory_max) {
            let effective = host_mem_total_bytes.min(v2_bytes);
            return Self {
                host_mem_total_bytes,
                cgroup_limit_bytes: Some(v2_bytes),
                effective_ram_bytes: effective,
                cgroup_version: 2,
            };
        }
        if let Some(v1_bytes) = cgroup_v1_limit.and_then(Self::parse_cgroup_v1_memory_limit) {
            let effective = host_mem_total_bytes.min(v1_bytes);
            return Self {
                host_mem_total_bytes,
                cgroup_limit_bytes: Some(v1_bytes),
                effective_ram_bytes: effective,
                cgroup_version: 1,
            };
        }
        Self {
            host_mem_total_bytes,
            cgroup_limit_bytes: None,
            effective_ram_bytes: host_mem_total_bytes,
            cgroup_version: 0,
        }
    }

    /// Detect live host + cgroup memory cap on Linux, falling back cleanly to 64 GiB elsewhere.
    pub fn detect() -> Self {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok();
        let v2 = std::fs::read_to_string("/sys/fs/cgroup/memory.max").ok();
        let v1 = std::fs::read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes").ok();
        Self::from_raw(meminfo.as_deref(), v2.as_deref(), v1.as_deref())
    }

    #[inline]
    pub fn effective_ram_gib(&self) -> f64 {
        (self.effective_ram_bytes as f64) / GIB_F64
    }
}

/// Detect cgroup-capped host RAM in GiB (`min(/proc/meminfo MemTotal, cgroup memory limit)`).
pub fn detect_host_ram_gib() -> f64 {
    CgroupMemoryInfo::detect().effective_ram_gib()
}

#[cfg(any(target_os = "linux", test))]
fn parse_stat_f_dev_shm_output(raw: &str) -> Option<(u64, u64)> {
    let mut parts = raw.split_whitespace();
    let unit = parts.next()?.parse::<u64>().ok()?;
    let total_blocks = parts.next()?.parse::<u64>().ok()?;
    let avail_blocks = parts.next()?.parse::<u64>().ok()?;
    if unit == 0 || total_blocks == 0 {
        return None;
    }
    Some((
        total_blocks.saturating_mul(unit),
        avail_blocks.saturating_mul(unit),
    ))
}

#[cfg(any(target_os = "linux", test))]
fn parse_df_posix_dev_shm_output(raw: &str) -> Option<(u64, u64)> {
    for line in raw.lines().skip(1) {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() >= 6 {
            let total_kb = cols[cols.len() - 5].parse::<u64>().ok()?;
            let avail_kb = cols[cols.len() - 3].parse::<u64>().ok()?;
            if total_kb > 0 {
                return Some((
                    total_kb.saturating_mul(1024),
                    avail_kb.saturating_mul(1024),
                ));
            }
        }
    }
    None
}

#[cfg(any(target_os = "linux", test))]
fn parse_tmpfs_size_bytes(spec: &str, host_mem_total_bytes: u64) -> Option<u64> {
    let s = spec.trim();
    if s.is_empty() {
        return None;
    }
    if let Some(pct_str) = s.strip_suffix('%') {
        let pct = pct_str.parse::<u64>().ok()?;
        return Some(host_mem_total_bytes.saturating_mul(pct) / 100);
    }
    let last = s.as_bytes().last().copied()?;
    let (num_str, mult) = match last {
        b'k' | b'K' => (&s[..s.len() - 1], 1024u64),
        b'm' | b'M' => (&s[..s.len() - 1], MIB),
        b'g' | b'G' => (&s[..s.len() - 1], GIB),
        _ => (s, 1u64),
    };
    let val = num_str.parse::<u64>().ok()?;
    Some(val.saturating_mul(mult))
}

#[cfg(any(target_os = "linux", test))]
fn parse_mountinfo_dev_shm_bytes(raw: &str, host_mem_total_bytes: u64) -> Option<(u64, u64)> {
    let mut found: Option<u64> = None;
    for line in raw.lines() {
        let Some((left, right)) = line.split_once(" - ") else {
            continue;
        };
        let left_cols: Vec<&str> = left.split_whitespace().collect();
        if left_cols.len() < 5 || left_cols[4] != "/dev/shm" {
            continue;
        }
        let right_cols: Vec<&str> = right.split_whitespace().collect();
        if right_cols.len() < 3 {
            continue;
        }
        let fstype = right_cols[0];
        let super_opts = right_cols[2];
        let mut size_bytes: Option<u64> = None;
        for opt in super_opts.split(',') {
            if let Some(spec) = opt.strip_prefix("size=") {
                size_bytes = parse_tmpfs_size_bytes(spec, host_mem_total_bytes);
                break;
            }
        }
        if size_bytes.is_none() && fstype == "tmpfs" && host_mem_total_bytes > 0 {
            size_bytes = Some(host_mem_total_bytes / 2);
        }
        if let Some(b) = size_bytes.filter(|&v| v > 0) {
            found = Some(b);
        }
    }
    found.map(|total| (total, total))
}

/// Probe `/dev/shm` `(total_bytes, available_bytes)` on Linux in pure safe Rust
/// (`stat -f`, `df -k -P`, and `/proc/self/mountinfo` fallback; zero `unsafe`, zero `extern "C"`).
pub fn probe_dev_shm_bytes() -> Option<(u64, u64)> {
    #[cfg(target_os = "linux")]
    {
        if let Ok(out) = std::process::Command::new("stat")
            .args(["-f", "-c", "%S %b %a", "/dev/shm"])
            .output()
        {
            if out.status.success() {
                if let Some(res) =
                    parse_stat_f_dev_shm_output(&String::from_utf8_lossy(&out.stdout))
                {
                    return Some(res);
                }
            }
        }
        if let Ok(out) = std::process::Command::new("df")
            .args(["-k", "-P", "/dev/shm"])
            .output()
        {
            if out.status.success() {
                if let Some(res) =
                    parse_df_posix_dev_shm_output(&String::from_utf8_lossy(&out.stdout))
                {
                    return Some(res);
                }
            }
        }
        let mountinfo = std::fs::read_to_string("/proc/self/mountinfo").ok()?;
        let host_mem_total = CgroupMemoryInfo::detect().host_mem_total_bytes;
        parse_mountinfo_dev_shm_bytes(&mountinfo, host_mem_total)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Convenience helper returning available `/dev/shm` bytes if readable.
pub fn probe_dev_shm_available_bytes() -> Option<u64> {
    probe_dev_shm_bytes().map(|(_, avail)| avail)
}

/// Host kernel, container `/dev/shm`, `rlimit`, CPU SIMD/governor, and PCIe IOMMU/ACS hints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostLimitsInfo {
    pub dev_shm_total_bytes: Option<u64>,
    pub dev_shm_avail_bytes: Option<u64>,
    pub rlimit_memlock_soft: Option<u64>,
    pub rlimit_memlock_hard: Option<u64>,
    pub rlimit_memlock_unlimited: bool,
    pub rlimit_nofile_soft: Option<u64>,
    pub rlimit_nofile_hard: Option<u64>,
    pub cpu_cores: usize,
    pub numa_node_count: usize,
    pub has_avx2: bool,
    pub has_avx512f: bool,
    pub cpu_governor: Option<String>,
    pub iommu_enabled_hint: bool,
    pub acs_override_hint: bool,
    pub kernel_cmdline_hints: Vec<String>,
}

impl Default for HostLimitsInfo {
    fn default() -> Self {
        Self {
            dev_shm_total_bytes: Some(4 * GIB),
            dev_shm_avail_bytes: Some(4 * GIB),
            rlimit_memlock_soft: None,
            rlimit_memlock_hard: None,
            rlimit_memlock_unlimited: true,
            rlimit_nofile_soft: Some(1_048_576),
            rlimit_nofile_hard: Some(1_048_576),
            cpu_cores: 32,
            numa_node_count: 1,
            has_avx2: true,
            has_avx512f: false,
            cpu_governor: Some("performance".to_string()),
            iommu_enabled_hint: false,
            acs_override_hint: false,
            kernel_cmdline_hints: Vec::new(),
        }
    }
}

impl HostLimitsInfo {
    /// Parse `/proc/self/limits` for `Max locked memory` and `Max open files`.
    pub fn parse_proc_self_limits(
        raw: &str,
    ) -> (Option<u64>, Option<u64>, bool, Option<u64>, Option<u64>) {
        let mut memlock_soft = None;
        let mut memlock_hard = None;
        let mut memlock_unlimited = false;
        let mut nofile_soft = None;
        let mut nofile_hard = None;

        let parse_val = |tok: &str| -> (Option<u64>, bool) {
            if tok.eq_ignore_ascii_case("unlimited") {
                (None, true)
            } else {
                (tok.parse::<u64>().ok(), false)
            }
        };

        for line in raw.lines() {
            if let Some(rest) = line.strip_prefix("Max locked memory") {
                let cols: Vec<&str> = rest.split_whitespace().collect();
                if cols.len() >= 2 {
                    let (s, s_unlim) = parse_val(cols[0]);
                    let (h, _h_unlim) = parse_val(cols[1]);
                    memlock_soft = s;
                    memlock_hard = h;
                    memlock_unlimited = s_unlim;
                }
            } else if let Some(rest) = line.strip_prefix("Max open files") {
                let cols: Vec<&str> = rest.split_whitespace().collect();
                if cols.len() >= 2 {
                    let (s, _) = parse_val(cols[0]);
                    let (h, _) = parse_val(cols[1]);
                    nofile_soft = s;
                    nofile_hard = h;
                }
            }
        }
        (
            memlock_soft,
            memlock_hard,
            memlock_unlimited,
            nofile_soft,
            nofile_hard,
        )
    }

    /// Parse `/proc/cpuinfo` `flags` line for `(has_avx2, has_avx512f)`.
    pub fn parse_cpuinfo_simd_flags(raw: &str) -> (bool, bool) {
        let mut has_avx2 = false;
        let mut has_avx512f = false;
        for line in raw.lines() {
            if let Some(rest) = line.strip_prefix("flags") {
                if let Some((_, flags)) = rest.split_once(':') {
                    for tok in flags.split_whitespace() {
                        if tok == "avx2" {
                            has_avx2 = true;
                        } else if tok == "avx512f" {
                            has_avx512f = true;
                        }
                    }
                    break;
                }
            }
        }
        (has_avx2, has_avx512f)
    }

    /// Parse `/proc/cmdline` for IOMMU and PCIe ACS override kernel flags.
    pub fn parse_kernel_cmdline_hints(raw: &str) -> (bool, bool, Vec<String>) {
        let mut iommu_enabled = false;
        let mut acs_override = false;
        let mut hints = Vec::new();
        for tok in raw.split_whitespace() {
            let lower = tok.to_ascii_lowercase();
            if lower.starts_with("intel_iommu=")
                || lower.starts_with("amd_iommu=")
                || lower.starts_with("iommu=")
                || lower.starts_with("pcie_acs_override=")
            {
                hints.push(tok.to_string());
                if matches!(
                    lower.as_str(),
                    "intel_iommu=on" | "amd_iommu=on" | "amd_iommu=force" | "iommu=force"
                ) {
                    iommu_enabled = true;
                }
                if lower == "iommu=pt" || lower == "iommu=off" || lower == "intel_iommu=off" {
                    iommu_enabled = false;
                }
                if lower.starts_with("pcie_acs_override=") {
                    acs_override = true;
                }
            }
        }
        (iommu_enabled, acs_override, hints)
    }

    /// Detect live host limits from Linux procfs/sysfs/statvfs with safe non-Linux fallback.
    pub fn detect() -> Self {
        let cpu_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(16);

        let (dev_shm_total_bytes, dev_shm_avail_bytes) = match probe_dev_shm_bytes() {
            Some((t, a)) => (Some(t), Some(a)),
            None => (None, None),
        };

        let (
            rlimit_memlock_soft,
            rlimit_memlock_hard,
            rlimit_memlock_unlimited,
            rlimit_nofile_soft,
            rlimit_nofile_hard,
        ) = std::fs::read_to_string("/proc/self/limits")
            .ok()
            .map(|raw| Self::parse_proc_self_limits(&raw))
            .unwrap_or((None, None, false, None, None));

        #[cfg(target_arch = "x86_64")]
        let (mut has_avx2, mut has_avx512f) = (
            std::is_x86_feature_detected!("avx2"),
            std::is_x86_feature_detected!("avx512f"),
        );
        #[cfg(not(target_arch = "x86_64"))]
        let (mut has_avx2, mut has_avx512f) = (false, false);

        if !has_avx2 && !has_avx512f {
            if let Ok(raw) = std::fs::read_to_string("/proc/cpuinfo") {
                let (a2, a512) = Self::parse_cpuinfo_simd_flags(&raw);
                has_avx2 = a2;
                has_avx512f = a512;
            }
        }

        let cpu_governor =
            std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());

        let (iommu_enabled_hint, acs_override_hint, kernel_cmdline_hints) =
            std::fs::read_to_string("/proc/cmdline")
                .ok()
                .map(|raw| Self::parse_kernel_cmdline_hints(&raw))
                .unwrap_or((false, false, Vec::new()));

        let numa_node_count = detect_sysfs_numa_node_count();

        Self {
            dev_shm_total_bytes,
            dev_shm_avail_bytes,
            rlimit_memlock_soft,
            rlimit_memlock_hard,
            rlimit_memlock_unlimited,
            rlimit_nofile_soft,
            rlimit_nofile_hard,
            cpu_cores,
            numa_node_count,
            has_avx2,
            has_avx512f,
            cpu_governor,
            iommu_enabled_hint,
            acs_override_hint,
            kernel_cmdline_hints,
        }
    }
}

fn detect_sysfs_numa_node_count() -> usize {
    let dir = Path::new("/sys/devices/system/node");
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 1;
    };
    let mut count = 0usize;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if let Some(rest) = s.strip_prefix("node") {
            if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
                count += 1;
            }
        }
    }
    count.max(1)
}

/// Read `/sys/bus/pci/devices/<bdf>/numa_node` on Linux (`None` if missing or `-1`).
pub fn read_pci_bdf_numa_node(bdf: &str) -> Option<i32> {
    let path = Path::new("/sys/bus/pci/devices")
        .join(bdf.trim())
        .join("numa_node");
    let raw = std::fs::read_to_string(path).ok()?;
    let v = raw.trim().parse::<i32>().ok()?;
    if v >= 0 {
        Some(v)
    } else {
        None
    }
}

/// Topology-aware NCCL environment recommendation (never forces `NCCL_P2P_LEVEL=SYS`
/// on dual-socket/multi-NUMA hosts; adapts `NCCL_BUFFSIZE` to `/dev/shm` capacity).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NcclEnvRecommendation {
    pub p2p_level: String,
    pub ignore_cpu_affinity: bool,
    pub buffsize_bytes: u64,
    pub shm_disable: bool,
    pub env_vars: Vec<(String, String)>,
    pub warnings: Vec<String>,
}

/// High-level multi-GPU deployment topology advisory (e.g. advising `DP2xTP4` vs `TP8`
/// on dual-socket 8-GPU hosts to keep TP collectives strictly intra-socket).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopologyRecommendation {
    pub tp: u32,
    pub dp: u32,
    pub ep: u32,
    pub dcp: u32,
    pub recommended_mode: String,
    pub prefer_dp_over_tp: bool,
    pub rationale: String,
    pub warnings: Vec<String>,
}

/// Compute verified intra-group UVA P2P DCP upper bound for `(tp, arch)` without EVER
/// trusting `has_nccl` alone (fixes non-P2P / ACS / `pix=2` startup `InvalidConfig` crashes).
pub fn max_dcp_for_tp_raw(
    tp: u32,
    arch: ModelArch,
    all_pairs_p2p: bool,
    intra_pair_p2p: bool,
    pix_group_size: u32,
    dual_root_complex: bool,
) -> u32 {
    if tp < 2 || arch == ModelArch::MuseGlimmer15_30B {
        return 1;
    }
    let arch_cap = match arch {
        ModelArch::Qwen4Moe35BA3B => match tp {
            8 => 4,
            4 => 2,
            _ => 1,
        },
        ModelArch::Qwen38Dense27B => {
            if tp >= 8 {
                4
            } else {
                1
            }
        }
        ModelArch::MuseGlimmer15_30B => 1,
    };
    let p2p_cap = if all_pairs_p2p && !dual_root_complex {
        tp
    } else if intra_pair_p2p || all_pairs_p2p {
        pix_group_size.max(1)
    } else {
        1
    };
    let bound = arch_cap.min(p2p_cap).min(tp);
    let mut d = floor_pow2_gpus(bound);
    while d > 1 && tp % d != 0 {
        d >>= 1;
    }
    d.max(1)
}

/// Unified per-rank runtime VRAM overhead model replacing the hardcoded `1.15 GiB` constant.
///
/// Accounts for:
/// - CUDA primary context, driver code image & cuBLAS/cuBLASLt handles/workspace
/// - Architecture activation scratch (`StaticArena`, MoE/HC/QSA or SWA buffers)
/// - NCCL communicator ring/tree buffers (scales with `tp` when `nccl_active && tp > 1`)
/// - Direct UVA P2P / CE-DMA staging buffers (scales with `tp` when `p2p_active && tp > 1`)
/// - Direct DCP2/4 workspace & CE-DMA buffers (when `dcp > 1`)
/// - Instantiated Decode CUDA Graph pools (`cuda_graph_buckets`)
pub fn estimate_runtime_vram_overhead_bytes(
    tp: u32,
    dcp: u32,
    arch: ModelArch,
    nccl_active: bool,
    p2p_active: bool,
    cuda_graph_buckets: usize,
) -> u64 {
    let base_cuda_ctx_mib: u64 = 320;
    let arch_scratch_mib: u64 = match arch {
        ModelArch::Qwen4Moe35BA3B => 320,
        ModelArch::Qwen38Dense27B => 256,
        ModelArch::MuseGlimmer15_30B => 288,
    };
    let nccl_mib: u64 = if nccl_active && tp > 1 {
        match tp {
            2 => 128,
            3..=4 => 224,
            _ => 384,
        }
    } else {
        0
    };
    let p2p_mib: u64 = if p2p_active && tp > 1 {
        match tp {
            2 => 48,
            3..=4 => 96,
            _ => 160,
        }
    } else {
        0
    };
    let dcp_mib: u64 = if dcp >= 4 {
        192
    } else if dcp >= 2 {
        96
    } else {
        0
    };
    let graph_mib: u64 = (cuda_graph_buckets.min(16) as u64).saturating_mul(24);
    base_cuda_ctx_mib
        .saturating_add(arch_scratch_mib)
        .saturating_add(nccl_mib)
        .saturating_add(p2p_mib)
        .saturating_add(dcp_mib)
        .saturating_add(graph_mib)
        .saturating_mul(MIB)
}

/// Single authoritative host & multi-GPU hardware topology record shared across
/// `sm75-core`, `sm75-cuda`, `sm75-engine`, `sm75-rt`, and `sm75-console`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostTopology {
    pub gpus: Vec<GpuDeviceTopology>,
    pub cgroup_mem: CgroupMemoryInfo,
    pub limits: HostLimitsInfo,
    pub all_pairs_p2p: bool,
    pub intra_pair_p2p: bool,
    pub switch_full_mesh: bool,
    #[serde(default)]
    pub has_pcie_switch_pairs: bool,
    pub dual_root_complex: bool,
    pub pix_group_size: u32,
    pub node_group_size: u32,
    pub p2p_verified: bool,
    pub has_nccl: bool,
}

impl Default for HostTopology {
    fn default() -> Self {
        Self::synthetic(4, 16.0, 56, false, false, 64.0, 1)
    }
}

impl HostTopology {
    /// Construct a deterministic synthetic `HostTopology` for unit tests and offline planning.
    #[allow(clippy::too_many_arguments)]
    pub fn synthetic(
        num_gpus: u32,
        vram_gib: f64,
        num_sms: u32,
        switch_full_mesh: bool,
        all_pairs_p2p: bool,
        host_ram_gib: f64,
        numa_nodes: usize,
    ) -> Self {
        let n = num_gpus.max(1);
        let numa = numa_nodes.max(1);
        let vram_bytes = if vram_gib.is_finite() && vram_gib > 0.0 {
            (vram_gib * GIB_F64).round() as u64
        } else {
            16 * GIB
        };
        let ram_bytes = if host_ram_gib.is_finite() && host_ram_gib > 0.0 {
            (host_ram_gib * GIB_F64).round() as u64
        } else {
            64 * GIB
        };
        let name = if num_sms <= 44 {
            "Tesla T4".to_string()
        } else if num_sms >= 72 {
            "TITAN RTX".to_string()
        } else if num_sms >= 68 {
            "GeForce RTX 2080 Ti".to_string()
        } else {
            "Tesla T10".to_string()
        };
        let per_numa = (n as usize).div_ceil(numa).max(1);
        let gpus = (0..n as i32)
            .map(|id| {
                let node = ((id as usize) / per_numa).min(numa - 1) as i32;
                GpuDeviceTopology::synthetic(id, name.clone(), num_sms, vram_bytes, Some(node))
            })
            .collect();
        let dual_rc = numa > 1;
        let pix_group_size = if n <= 1 {
            1
        } else if switch_full_mesh {
            n.min(4)
        } else if n >= 8 && !dual_rc {
            4
        } else {
            2
        };
        let node_group_size = if dual_rc {
            ((n as usize) / numa).max(1) as u32
        } else {
            n
        };
        let mut limits = HostLimitsInfo::default();
        limits.numa_node_count = numa;
        Self {
            gpus,
            cgroup_mem: CgroupMemoryInfo {
                host_mem_total_bytes: ram_bytes,
                cgroup_limit_bytes: None,
                effective_ram_bytes: ram_bytes,
                cgroup_version: 0,
            },
            limits,
            all_pairs_p2p: (switch_full_mesh || all_pairs_p2p) && n > 1,
            intra_pair_p2p: n >= 2,
            switch_full_mesh: switch_full_mesh && n > 1,
            has_pcie_switch_pairs: switch_full_mesh && n > 1,
            dual_root_complex: dual_rc,
            pix_group_size,
            node_group_size,
            p2p_verified: false,
            has_nccl: n > 1,
        }
    }

    /// Assemble an authoritative `HostTopology` from probed GPU descriptors and P2P flags.
    #[allow(clippy::too_many_arguments)]
    pub fn from_probed(
        gpus: Vec<GpuDeviceTopology>,
        all_pairs_p2p: bool,
        intra_pair_p2p: bool,
        switch_full_mesh: bool,
        pix_group_size: u32,
        node_group_size: u32,
        p2p_verified: bool,
        has_nccl: bool,
    ) -> Self {
        let cgroup_mem = CgroupMemoryInfo::detect();
        let limits = HostLimitsInfo::detect();
        let distinct_gpu_numa: BTreeSet<i32> = gpus
            .iter()
            .filter_map(|g| g.numa_node.filter(|&n| n >= 0))
            .collect();
        let n = gpus.len().max(1) as u32;
        let dual_root_complex =
            distinct_gpu_numa.len() > 1 || (node_group_size > 0 && node_group_size < n);
        Self {
            gpus,
            cgroup_mem,
            limits,
            all_pairs_p2p,
            intra_pair_p2p,
            switch_full_mesh,
            has_pcie_switch_pairs: switch_full_mesh,
            dual_root_complex,
            pix_group_size: pix_group_size.clamp(1, n),
            node_group_size: node_group_size.clamp(1, n),
            p2p_verified,
            has_nccl,
        }
    }

    /// Record whether adjacent GPU pairs sit behind physical PCIe Switches (e.g. Switchtec `PIX`).
    pub fn with_pcie_switch_pairs(mut self, has_switch_pairs: bool) -> Self {
        self.has_pcie_switch_pairs = self.switch_full_mesh || has_switch_pairs;
        self
    }

    /// Detect host memory/limits/NUMA/GPU topology without requiring `sm75-cuda` (respects
    /// `cuda_visible_devices` or `CUDA_VISIBLE_DEVICES`, cgroup memory limits, and sysfs NUMA).
    pub fn detect_host_only(cuda_visible_devices: Option<&str>) -> Self {
        let cgroup_mem = CgroupMemoryInfo::detect();
        let limits = HostLimitsInfo::detect();
        let env_cvd = std::env::var("CUDA_VISIBLE_DEVICES").ok();
        let mask_raw = cuda_visible_devices
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| env_cvd.as_deref().map(str::trim).filter(|s| !s.is_empty()));
        let masked_ids = mask_raw.and_then(parse_cuda_visible_devices);

        let gpus = probe_nvidia_smi_devices(masked_ids.as_deref()).unwrap_or_else(|| {
            let ids = masked_ids.unwrap_or_else(|| vec![0, 1, 2, 3]);
            ids.into_iter()
                .map(|id| GpuDeviceTopology::synthetic(id, "Tesla T10", 56, 16 * GIB, Some(0)))
                .collect()
        });

        let n = gpus.len().max(1) as u32;
        let distinct_numa: BTreeSet<i32> = gpus
            .iter()
            .filter_map(|g| g.numa_node.filter(|&x| x >= 0))
            .collect();
        let dual_root_complex = distinct_numa.len() > 1;
        let node_group_size = if dual_root_complex {
            (n / (distinct_numa.len() as u32).max(1)).max(1)
        } else {
            n
        };
        let pix_group_size = if n <= 1 {
            1
        } else if n >= 8 && !dual_root_complex {
            4
        } else {
            2
        };

        Self {
            gpus,
            cgroup_mem,
            limits,
            all_pairs_p2p: false,
            intra_pair_p2p: n >= 2,
            switch_full_mesh: false,
            has_pcie_switch_pairs: false,
            dual_root_complex,
            pix_group_size,
            node_group_size,
            p2p_verified: false,
            has_nccl: n > 1,
        }
    }

    #[inline]
    pub fn visible_gpus(&self) -> u32 {
        self.gpus.len().max(1) as u32
    }

    pub fn device_ids(&self) -> Vec<i32> {
        self.gpus.iter().map(|g| g.device_id).collect()
    }

    pub fn min_vram_bytes(&self) -> u64 {
        self.gpus
            .iter()
            .map(|g| g.total_vram_bytes)
            .filter(|&b| b > 0)
            .min()
            .unwrap_or(16 * GIB)
    }

    pub fn min_sm_count(&self) -> u32 {
        self.gpus
            .iter()
            .map(|g| g.multi_processor_count)
            .filter(|&s| s > 0)
            .min()
            .unwrap_or(56)
    }

    pub fn primary_gpu_name(&self) -> &str {
        self.gpus
            .first()
            .map(|g| g.name.as_str())
            .unwrap_or("Tesla T10")
    }

    /// Count distinct NUMA nodes hosting visible GPUs (falls back to `limits.numa_node_count`).
    pub fn distinct_numa_nodes(&self) -> usize {
        let gpu_nodes: BTreeSet<i32> = self
            .gpus
            .iter()
            .filter_map(|g| g.numa_node.filter(|&n| n >= 0))
            .collect();
        if !gpu_nodes.is_empty() {
            gpu_nodes.len()
        } else if self.dual_root_complex {
            2
        } else {
            self.limits.numa_node_count.max(1)
        }
    }

    #[inline]
    pub fn is_dual_socket(&self) -> bool {
        self.dual_root_complex || self.distinct_numa_nodes() > 1
    }

    /// Authoritative verified intra-group UVA P2P DCP cap for `(tp, arch)` (never trusts `has_nccl`).
    pub fn max_dcp_for_tp(&self, tp: u32, arch: ModelArch) -> u32 {
        max_dcp_for_tp_raw(
            tp,
            arch,
            self.all_pairs_p2p,
            self.intra_pair_p2p,
            self.pix_group_size,
            self.dual_root_complex,
        )
    }

    /// Compute safe, topology-aware NCCL environment variables.
    ///
    /// - NEVER forces `NCCL_P2P_LEVEL=SYS` on multi-NUMA / dual-socket hosts (uses `PXB` or `PIX`
    ///   plus `NCCL_IGNORE_CPU_AFFINITY=0` to avoid cross-UPI PCIe P2P hangs).
    /// - Uses `LOC` when P2P is disabled/blocked by ACS/IOMMU.
    /// - Scales `NCCL_BUFFSIZE` to `/dev/shm` available bytes and warns when `/dev/shm < 512 MiB`.
    pub fn recommended_nccl_env(&self) -> NcclEnvRecommendation {
        let dual_socket = self.is_dual_socket();
        let mut warnings = Vec::new();

        let p2p_level = if !self.all_pairs_p2p && !self.intra_pair_p2p {
            "LOC".to_string()
        } else if dual_socket {
            if self.all_pairs_p2p || self.pix_group_size >= 4 {
                "PXB".to_string()
            } else {
                "PIX".to_string()
            }
        } else if self.all_pairs_p2p {
            if self.switch_full_mesh {
                "PXB".to_string()
            } else {
                "PHB".to_string()
            }
        } else if !self.p2p_verified {
            // Single-socket host prior to live P2P verification: allow root-bridge PHB
            // instead of artificially capping NCCL to PIX.
            "PHB".to_string()
        } else {
            "PIX".to_string()
        };

        // Never ignore CPU affinity on multi-NUMA hosts so NCCL threads stay local to each socket.
        let ignore_cpu_affinity = false;

        let (buffsize_bytes, shm_disable) = match self.limits.dev_shm_avail_bytes {
            Some(avail) if avail < 64 * MIB => {
                warnings.push(format!(
                    "/dev/shm available ({} MiB) < 64 MiB: disabling NCCL SHM; restart container with --shm-size=4g",
                    avail / MIB
                ));
                (1 * MIB, true)
            }
            Some(avail) if avail < 512 * MIB => {
                warnings.push(format!(
                    "/dev/shm available ({} MiB) < 512 MiB: capping NCCL_BUFFSIZE=2 MiB; recommend --shm-size=4g",
                    avail / MIB
                ));
                (2 * MIB, false)
            }
            Some(avail) if avail < 2 * GIB => (4 * MIB, false),
            Some(_) => (8 * MIB, false),
            None => (4 * MIB, false),
        };

        if self.limits.iommu_enabled_hint && !self.limits.acs_override_hint && self.visible_gpus() > 1
        {
            warnings.push(
                "IOMMU active without passthrough (iommu=pt): may throttle or block GPU P2P DMA"
                    .to_string(),
            );
        }

        let mut env_vars = vec![
            ("NCCL_P2P_LEVEL".to_string(), p2p_level.clone()),
            (
                "NCCL_IGNORE_CPU_AFFINITY".to_string(),
                if ignore_cpu_affinity { "1" } else { "0" }.to_string(),
            ),
            ("NCCL_BUFFSIZE".to_string(), buffsize_bytes.to_string()),
        ];
        if shm_disable {
            env_vars.push(("NCCL_SHM_DISABLE".to_string(), "1".to_string()));
        }

        NcclEnvRecommendation {
            p2p_level,
            ignore_cpu_affinity,
            buffsize_bytes,
            shm_disable,
            env_vars,
            warnings,
        }
    }

    /// Recommend optimal `(tp, dp, ep, dcp)` deployment layout for this host & model.
    ///
    /// On dual-socket 8-GPU hosts, advises `DP2xTP4` over `TP8` by default so each TP4 island
    /// stays strictly within one NUMA socket (zero cross-UPI AllReduce traffic).
    pub fn recommend_topology(
        &self,
        arch: ModelArch,
        prefer_ultra_long_ctx: bool,
    ) -> TopologyRecommendation {
        let gpus = self.visible_gpus();
        let mut warnings = Vec::new();
        let (tp, dp, prefer_dp_over_tp, mode, rationale) = if gpus >= 8 && self.is_dual_socket() {
            if prefer_ultra_long_ctx {
                warnings.push(
                    "Dual-socket 8-GPU TP8 crosses UPI/QPI; use DP2xTP4 for higher aggregate throughput"
                        .to_string(),
                );
                (
                    8,
                    1,
                    false,
                    "TP8".to_string(),
                    "Dual-socket 8-GPU configured for TP8 single-island ultra-long context".to_string(),
                )
            } else {
                (
                    4,
                    2,
                    true,
                    "DP2xTP4".to_string(),
                    "Dual-socket 8-GPU host detected: DP2xTP4 keeps each TP4 island strictly intra-socket (zero cross-UPI AllReduce)".to_string(),
                )
            }
        } else {
            let tp = floor_pow2_gpus(gpus);
            (
                tp,
                1,
                false,
                format!("TP{tp}"),
                format!("Single-domain {gpus}-GPU host mapped to TP{tp}"),
            )
        };
        let ep = match arch {
            ModelArch::Qwen4Moe35BA3B => tp.min(4),
            ModelArch::Qwen38Dense27B | ModelArch::MuseGlimmer15_30B => 1,
        };
        let dcp = self.max_dcp_for_tp(tp, arch);
        if dcp == 1 && tp >= 4 && arch == ModelArch::Qwen4Moe35BA3B {
            warnings.push(
                "No verified intra-group UVA P2P detected; auto-resolved DCP=1 for safe startup"
                    .to_string(),
            );
        }
        TopologyRecommendation {
            tp,
            dp,
            ep,
            dcp,
            recommended_mode: mode,
            prefer_dp_over_tp,
            rationale,
            warnings,
        }
    }
}

fn infer_fallback_sms_from_name(name: &str, vram_bytes: u64) -> u32 {
    let lower = name.to_ascii_lowercase();
    if lower.contains("titan") || lower.contains("rtx 6000") || lower.contains("rtx 8000") {
        72
    } else if lower.contains("2080 ti") || lower.contains("2080ti") {
        68
    } else if lower.contains("t4") {
        40
    } else if lower.contains("t10") || lower.contains("2080") {
        56
    } else if vram_bytes >= 20 * GIB {
        72
    } else if vram_bytes <= 12 * GIB {
        68
    } else {
        56
    }
}

fn normalize_nvidia_smi_bdf(raw: &str) -> Option<String> {
    let s = raw.trim().to_ascii_lowercase();
    let parts: Vec<&str> = s.split(':').collect();
    if parts.len() == 3 {
        let dom = parts[0].trim_start_matches("0000");
        let dom_hex = u32::from_str_radix(if dom.is_empty() { "0" } else { dom }, 16).ok()?;
        return Some(format!("{dom_hex:04x}:{}:{}", parts[1], parts[2]));
    }
    None
}

fn probe_nvidia_smi_devices(mask: Option<&[i32]>) -> Option<Vec<GpuDeviceTopology>> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total,pci.bus_id",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut all = Vec::new();
    for line in stdout.lines() {
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < 4 {
            continue;
        }
        let Ok(idx) = cols[0].trim().parse::<i32>() else {
            continue;
        };
        let name = cols[1].trim().to_string();
        let vram_mib = cols[2].trim().parse::<u64>().unwrap_or(16_384);
        let vram_bytes = vram_mib.saturating_mul(MIB);
        let pci_bdf = normalize_nvidia_smi_bdf(cols[3]);
        let numa_node = pci_bdf.as_deref().and_then(read_pci_bdf_numa_node);
        let sms = infer_fallback_sms_from_name(&name, vram_bytes);
        all.push(GpuDeviceTopology {
            device_id: idx,
            name,
            compute_major: 7,
            compute_minor: 5,
            multi_processor_count: sms,
            total_vram_bytes: vram_bytes,
            pci_bdf,
            numa_node,
            switch_parent: None,
        });
    }
    if all.is_empty() {
        return None;
    }
    if let Some(m) = mask {
        let filtered: Vec<GpuDeviceTopology> = m
            .iter()
            .filter_map(|&id| all.iter().find(|g| g.device_id == id).cloned())
            .collect();
        if !filtered.is_empty() {
            return Some(filtered);
        }
    }
    Some(all)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cgroup_v2_and_v1_memory_caps_against_proc_meminfo() {
        let meminfo = "MemTotal:       268435456 kB\nMemFree:        10000000 kB\n"; // 256 GiB
        // Cgroup v2 32 GiB cap overrides 256 GiB host RAM.
        let v2_32g = CgroupMemoryInfo::from_raw(Some(meminfo), Some("34359738368\n"), None);
        assert_eq!(v2_32g.cgroup_version, 2);
        assert_eq!(v2_32g.effective_ram_bytes, 32 * GIB);
        assert!((v2_32g.effective_ram_gib() - 32.0).abs() < 1e-6);

        // Cgroup v2 "max" falls through to full host MemTotal.
        let v2_max = CgroupMemoryInfo::from_raw(Some(meminfo), Some("max\n"), None);
        assert_eq!(v2_max.cgroup_version, 0);
        assert_eq!(v2_max.effective_ram_bytes, 256 * GIB);

        // Cgroup v1 huge sentinel (9223372036854771712) means uncapped -> 256 GiB.
        let v1_unlim =
            CgroupMemoryInfo::from_raw(Some(meminfo), None, Some("9223372036854771712\n"));
        assert_eq!(v1_unlim.cgroup_version, 0);
        assert_eq!(v1_unlim.effective_ram_bytes, 256 * GIB);

        // Cgroup v1 48 GiB cap overrides 256 GiB host RAM.
        let v1_48g = CgroupMemoryInfo::from_raw(Some(meminfo), None, Some("51539607552\n"));
        assert_eq!(v1_48g.cgroup_version, 1);
        assert_eq!(v1_48g.effective_ram_bytes, 48 * GIB);
    }

    #[test]
    fn proc_limits_cpuinfo_and_cmdline_parsers() {
        let limits_txt = "\
Limit                     Soft Limit           Hard Limit           Units
Max locked memory         65536                65536                bytes
Max open files            1048576              1048576              files
";
        let (ms, mh, mu, ns, nh) = HostLimitsInfo::parse_proc_self_limits(limits_txt);
        assert_eq!(ms, Some(65536));
        assert_eq!(mh, Some(65536));
        assert!(!mu);
        assert_eq!(ns, Some(1_048_576));
        assert_eq!(nh, Some(1_048_576));

        let unlim_txt = "Max locked memory         unlimited            unlimited            bytes\n";
        let (ms2, mh2, mu2, _, _) = HostLimitsInfo::parse_proc_self_limits(unlim_txt);
        assert_eq!(ms2, None);
        assert_eq!(mh2, None);
        assert!(mu2);

        // Finite soft limit with unlimited hard limit MUST NOT be misreported as unlimited.
        let finite_soft_txt =
            "Max locked memory         65536                unlimited            bytes\n";
        let (ms3, mh3, mu3, _, _) = HostLimitsInfo::parse_proc_self_limits(finite_soft_txt);
        assert_eq!(ms3, Some(65536));
        assert_eq!(mh3, None);
        assert!(!mu3);

        // Pure safe /dev/shm parsers (stat -f, df -k -P, /proc/self/mountinfo).
        assert_eq!(
            parse_stat_f_dev_shm_output("4096 1048576 1000000\n"),
            Some((4 * GIB, 1_000_000 * 4096))
        );
        assert_eq!(
            parse_df_posix_dev_shm_output(
                "Filesystem 1024-blocks Used Available Capacity Mounted on\n\
                 shm 4194304 1024 4193280 1% /dev/shm\n"
            ),
            Some((4 * GIB, 4_193_280 * 1024))
        );
        assert_eq!(
            parse_mountinfo_dev_shm_bytes(
                "28 24 0:22 / /dev/shm rw,nosuid,nodev shared:4 - tmpfs shm rw,size=65536k\n",
                64 * GIB
            ),
            Some((64 * MIB, 64 * MIB))
        );
        assert_eq!(
            parse_mountinfo_dev_shm_bytes(
                "28 24 0:22 / /dev/shm rw,nosuid,nodev - tmpfs tmpfs rw\n",
                64 * GIB
            ),
            Some((32 * GIB, 32 * GIB))
        );

        let cpuinfo = "processor : 0\nflags : fpu vme avx avx2 f16c avx512f\n";
        assert_eq!(HostLimitsInfo::parse_cpuinfo_simd_flags(cpuinfo), (true, true));

        let (iommu_on, acs_off, hints) =
            HostLimitsInfo::parse_kernel_cmdline_hints("BOOT_IMAGE=/vmlinuz intel_iommu=on quiet");
        assert!(iommu_on);
        assert!(!acs_off);
        assert_eq!(hints, vec!["intel_iommu=on"]);

        let (iommu_pt, acs_on, _) = HostLimitsInfo::parse_kernel_cmdline_hints(
            "intel_iommu=on iommu=pt pcie_acs_override=downstream,multifunction",
        );
        assert!(!iommu_pt);
        assert!(acs_on);
    }

    #[test]
    fn estimate_runtime_vram_overhead_bytes_scales_monotonically() {
        let tp1_off =
            estimate_runtime_vram_overhead_bytes(1, 1, ModelArch::Qwen4Moe35BA3B, false, false, 0);
        let tp1_cg =
            estimate_runtime_vram_overhead_bytes(1, 1, ModelArch::Qwen4Moe35BA3B, false, false, 3);
        let tp4_dcp2 =
            estimate_runtime_vram_overhead_bytes(4, 2, ModelArch::Qwen4Moe35BA3B, true, true, 3);
        let tp8_dcp4 =
            estimate_runtime_vram_overhead_bytes(8, 4, ModelArch::Qwen4Moe35BA3B, true, true, 3);
        let tp4_no_nccl =
            estimate_runtime_vram_overhead_bytes(4, 2, ModelArch::Qwen4Moe35BA3B, false, true, 3);

        assert!(tp1_cg > tp1_off);
        assert!(tp4_dcp2 > tp4_no_nccl);
        assert!(tp4_dcp2 > tp1_cg);
        assert!(tp8_dcp4 > tp4_dcp2);
        // Reference 4xT10 TP4+DCP2 sits tightly around ~1.10 GiB (matching measured ~1.15 GiB).
        assert!(tp4_dcp2 >= 1024 * MIB && tp4_dcp2 <= 1280 * MIB);
        // TP8+DCP4 accurately exceeds legacy hardcoded 1.15 GiB constant.
        assert!(tp8_dcp4 > (1.25 * GIB_F64) as u64);
    }

    #[test]
    fn recommended_nccl_env_dual_socket_pxb_vs_single_socket_and_shm_cap() {
        // 1. Dual-socket 8-GPU G292 (all_pairs_p2p=true, numa=2): NEVER SYS -> PXB + affinity=0!
        let mut g292 = HostTopology::synthetic(8, 16.0, 56, false, true, 256.0, 2);
        g292.limits.dev_shm_avail_bytes = Some(4 * GIB);
        let rec_g292 = g292.recommended_nccl_env();
        assert_eq!(rec_g292.p2p_level, "PXB");
        assert_ne!(rec_g292.p2p_level, "SYS");
        assert!(!rec_g292.ignore_cpu_affinity);
        assert_eq!(rec_g292.buffsize_bytes, 8 * MIB);
        assert!(!rec_g292.shm_disable);
        assert!(rec_g292
            .env_vars
            .contains(&("NCCL_IGNORE_CPU_AFFINITY".to_string(), "0".to_string())));

        // 2. Dual-socket 8-GPU with tight 64 MiB Docker /dev/shm -> 2 MiB BUFFSIZE + warning.
        g292.limits.dev_shm_avail_bytes = Some(64 * MIB);
        let rec_tight = g292.recommended_nccl_env();
        assert_eq!(rec_tight.buffsize_bytes, 2 * MIB);
        assert!(!rec_tight.warnings.is_empty());

        // 3. Single-socket 4-GPU all-pairs P2P (non-switch PHB) -> PHB.
        let single_phb = HostTopology::synthetic(4, 16.0, 56, false, true, 64.0, 1);
        let rec_single = single_phb.recommended_nccl_env();
        assert_eq!(rec_single.p2p_level, "PHB");

        // 4. Non-P2P / ACS-blocked host -> LOC.
        let mut no_p2p = HostTopology::synthetic(4, 16.0, 56, false, false, 64.0, 1);
        no_p2p.all_pairs_p2p = false;
        no_p2p.intra_pair_p2p = false;
        let rec_loc = no_p2p.recommended_nccl_env();
        assert_eq!(rec_loc.p2p_level, "LOC");

        // 5. Dual-socket 8-GPU topology advisory recommends DP2xTP4 by default.
        let adv = g292.recommend_topology(ModelArch::Qwen4Moe35BA3B, false);
        assert_eq!(adv.tp, 4);
        assert_eq!(adv.dp, 2);
        assert_eq!(adv.recommended_mode, "DP2xTP4");
        assert!(adv.prefer_dp_over_tp);
    }

    #[test]
    fn max_dcp_for_tp_never_trusts_nccl_and_respects_pix_cap() {
        // Non-P2P host with has_nccl=true MUST resolve dcp=1!
        let mut no_p2p = HostTopology::synthetic(8, 16.0, 56, false, false, 128.0, 2);
        no_p2p.all_pairs_p2p = false;
        no_p2p.intra_pair_p2p = false;
        no_p2p.pix_group_size = 1;
        no_p2p.has_nccl = true;
        assert_eq!(no_p2p.max_dcp_for_tp(8, ModelArch::Qwen4Moe35BA3B), 1);
        assert_eq!(no_p2p.max_dcp_for_tp(4, ModelArch::Qwen4Moe35BA3B), 1);

        // Dual-socket 8-GPU 4xSwitchtec pix=2 caps DCP at 2 (not 4!).
        let mut pix2_8 = HostTopology::synthetic(8, 16.0, 56, false, false, 256.0, 2);
        pix2_8.intra_pair_p2p = true;
        pix2_8.pix_group_size = 2;
        assert_eq!(pix2_8.max_dcp_for_tp(8, ModelArch::Qwen4Moe35BA3B), 2);
        assert_eq!(pix2_8.max_dcp_for_tp(4, ModelArch::Qwen4Moe35BA3B), 2);

        // Dual-RC 8-GPU 4+4 pix=4 allows DCP=4 on TP=8.
        let mut pix4_8 = HostTopology::synthetic(8, 16.0, 56, false, false, 256.0, 2);
        pix4_8.intra_pair_p2p = true;
        pix4_8.pix_group_size = 4;
        assert_eq!(pix4_8.max_dcp_for_tp(8, ModelArch::Qwen4Moe35BA3B), 4);
    }
}
