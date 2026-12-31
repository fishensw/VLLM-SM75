use crate::config::{now_ms, AppError, AppResult};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::Read;
use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::process::Command;

const QUERY_FIELDS: &[&str] = &[
    "index",
    "uuid",
    "name",
    "memory.used",
    "memory.total",
    "utilization.gpu",
    "temperature.gpu",
    "power.draw",
    "pstate",
    "pci.bus_id",
    "clocks.gr",
    "clocks.mem",
    "pcie.link.gen.current",
    "pcie.link.gen.max",
    "pcie.link.width.current",
    "pcie.link.width.max",
];

const NVAPI_CANDIDATES: &[&str] = &[
    "/usr/lib64/libnvidia-api.so.1",
    "/usr/local/nvidia/lib64/libnvidia-api.so.1",
    "/usr/local/nvidia/lib/libnvidia-api.so.1",
    "/usr/lib/x86_64-linux-gnu/libnvidia-api.so.1",
    "/usr/local/lib/libnvidia-api.so.1",
    "/lib/x86_64-linux-gnu/libnvidia-api.so.1",
];

const GPU_HISTORY_WINDOW_MS: i64 = 300_000; // 5 minutes
const GPU_HISTORY_MAX_POINTS: usize = 150; // 5m at 2s tick
const P2P_CACHE_TTL_MS: i64 = 300_000; // topology is static at runtime; refresh every 5m or on fresh=true
const PROBE_NEG_CACHE_MS: i64 = 5_000;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct PcieLinkInfo {
    #[serde(rename = "gen")]
    pub current_gen: Option<u32>,
    pub max_gen: Option<u32>,
    pub width: Option<u32>,
    pub max_width: Option<u32>,
    pub bdf: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GpuHistoryPoint {
    pub ts: i64,
    pub temp_c: Option<f64>,
    pub power_w: Option<f64>,
    pub util_pct: Option<f64>,
    pub vram_pct: Option<f64>,
    pub pcie_rx_kbps: Option<f64>,
    pub pcie_tx_kbps: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct P2pMatrix {
    pub gpus: Vec<u32>,
    pub read_matrix: Vec<Vec<String>>,
    pub write_matrix: Vec<Vec<String>>,
    pub all_pairs_p2p: bool,
    pub intra_pair_p2p: bool,
    pub switch_full_mesh: bool,
    pub raw_topo: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuInfo {
    pub index: u32,
    pub uuid: Option<String>,
    pub name: Option<String>,
    #[serde(rename = "usedMiB")]
    pub used_mib: Option<f64>,
    #[serde(rename = "totalMiB")]
    pub total_mib: Option<f64>,
    pub util: Option<f64>,
    pub temp: Option<f64>,
    pub power: Option<f64>,
    pub pstate: Option<String>,
    pub bdf: Option<String>,
    #[serde(rename = "coreMHz")]
    pub core_mhz: Option<f64>,
    #[serde(rename = "memoryMHz")]
    pub memory_mhz: Option<f64>,
    pub pcie_gen: Option<u32>,
    pub pcie_max_gen: Option<u32>,
    pub pcie_width: Option<u32>,
    pub pcie_max_width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pcie_link: Option<PcieLinkInfo>,
    #[serde(rename = "rxKBps")]
    pub rx_kbps: Option<f64>,
    #[serde(rename = "txKBps")]
    pub tx_kbps: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareSnapshot {
    pub time: f64,
    pub available: bool,
    pub gpus: Vec<GpuInfo>,
    pub pcie_sampling: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unavailable_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p2p: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p2p_matrix: Option<P2pMatrix>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub topology: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p2p_meaning: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history: Option<BTreeMap<u32, Vec<GpuHistoryPoint>>>,
}

impl Default for HardwareSnapshot {
    fn default() -> Self {
        Self {
            time: (now_ms() as f64) / 1000.0,
            available: false,
            gpus: Vec::new(),
            pcie_sampling: "nvidia-smi passive sample (RX/TX unavailable)".to_string(),
            unavailable_reason: None,
            p2p: None,
            p2p_matrix: None,
            topology: None,
            p2p_meaning: None,
            history: None,
        }
    }
}

#[derive(Debug, Clone)]
struct CachedP2pEntry {
    at_ms: i64,
    matrix: P2pMatrix,
    pairs: Vec<Value>,
    topology: Value,
    meaning: String,
}

pub struct HardwareMonitor {
    rt_bin: std::path::PathBuf,
    cached: RwLock<(i64, HardwareSnapshot)>,
    history: RwLock<BTreeMap<u32, VecDeque<GpuHistoryPoint>>>,
    p2p_cache: RwLock<Option<CachedP2pEntry>>,
    probed_summary: RwLock<Option<(i64, usize, Option<u64>)>>,
}

impl HardwareMonitor {
    pub fn new(rt_bin: std::path::PathBuf) -> Self {
        Self {
            rt_bin,
            cached: RwLock::new((0, HardwareSnapshot::default())),
            history: RwLock::new(BTreeMap::new()),
            p2p_cache: RwLock::new(None),
            probed_summary: RwLock::new(None),
        }
    }

    pub fn latest_cached(&self) -> HardwareSnapshot {
        let mut snap = self.cached.read().1.clone();
        let hist = self.gpu_history();
        if !hist.is_empty() {
            snap.history = Some(hist);
        }
        snap
    }

    /// Return the 5-minute rolling history ring (up to 150 points at 2s) for all GPUs.
    pub fn gpu_history(&self) -> BTreeMap<u32, Vec<GpuHistoryPoint>> {
        let cutoff = now_ms() - GPU_HISTORY_WINDOW_MS;
        let map = self.history.read();
        let mut out = BTreeMap::new();
        for (&idx, q) in map.iter() {
            let pts: Vec<GpuHistoryPoint> = q
                .iter()
                .filter(|p| p.ts >= cutoff)
                .cloned()
                .collect();
            out.insert(idx, pts);
        }
        out
    }

    /// Return the 5-minute rolling history ring for a single GPU index.
    pub fn gpu_history_for(&self, index: u32) -> Vec<GpuHistoryPoint> {
        let cutoff = now_ms() - GPU_HISTORY_WINDOW_MS;
        self.history
            .read()
            .get(&index)
            .map(|q| q.iter().filter(|p| p.ts >= cutoff).cloned().collect())
            .unwrap_or_default()
    }

    /// Record a per-GPU sample into the 5-minute 150-point rolling history ring.
    pub fn record_history_sample(&self, gpus: &[GpuInfo], ts_ms: i64) {
        if gpus.is_empty() {
            return;
        }
        let cutoff = ts_ms - GPU_HISTORY_WINDOW_MS;
        let mut map = self.history.write();
        for g in gpus {
            let vram_pct = match (g.used_mib, g.total_mib) {
                (Some(u), Some(t)) if t > 0.0 && u >= 0.0 => Some(((u / t) * 100.0).clamp(0.0, 100.0)),
                _ => None,
            };
            let pt = GpuHistoryPoint {
                ts: ts_ms,
                temp_c: g.temp,
                power_w: g.power,
                util_pct: g.util,
                vram_pct,
                pcie_rx_kbps: g.rx_kbps,
                pcie_tx_kbps: g.tx_kbps,
            };
            let q = map
                .entry(g.index)
                .or_insert_with(|| VecDeque::with_capacity(GPU_HISTORY_MAX_POINTS + 4));
            q.push_back(pt);
            while let Some(front) = q.front() {
                if front.ts < cutoff || q.len() > GPU_HISTORY_MAX_POINTS {
                    q.pop_front();
                } else {
                    break;
                }
            }
        }
    }

    pub fn cached_p2p_matrix(&self) -> Option<P2pMatrix> {
        self.p2p_cache.read().as_ref().map(|c| c.matrix.clone())
    }

    /// Fetch or return cached P2P capability matrix (P8-safe, non-blocking).
    pub async fn p2p_matrix(&self, fresh: bool) -> Option<P2pMatrix> {
        let now = now_ms();
        if !fresh {
            if let Some(ref c) = *self.p2p_cache.read() {
                if now - c.at_ms < P2P_CACHE_TTL_MS {
                    return Some(c.matrix.clone());
                }
            }
        }
        let entry = query_p2p_topology().await;
        let mat = entry.matrix.clone();
        *self.p2p_cache.write() = Some(entry);
        Some(mat)
    }

    pub async fn sample(&self, p2p: bool, fresh: bool) -> HardwareSnapshot {
        let now = now_ms();
        let mut snap = if !fresh {
            let (at, cached_snap) = self.cached.read().clone();
            if at > 0 && now - at < 3000 {
                cached_snap
            } else {
                let s = read_hardware(&self.rt_bin, false).await;
                let ts = now_ms();
                if s.available && !s.gpus.is_empty() {
                    self.record_history_sample(&s.gpus, ts);
                    self.update_probed_summary_from_gpus(&s.gpus, ts);
                }
                *self.cached.write() = (ts, s.clone());
                s
            }
        } else {
            let s = read_hardware(&self.rt_bin, false).await;
            let ts = now_ms();
            if s.available && !s.gpus.is_empty() {
                self.record_history_sample(&s.gpus, ts);
                self.update_probed_summary_from_gpus(&s.gpus, ts);
            }
            *self.cached.write() = (ts, s.clone());
            s
        };

        if p2p {
            let cached_entry = if !fresh {
                self.p2p_cache
                    .read()
                    .clone()
                    .filter(|c| now_ms() - c.at_ms < P2P_CACHE_TTL_MS)
            } else {
                None
            };
            let entry = match cached_entry {
                Some(c) => c,
                None => {
                    let fetched = query_p2p_topology().await;
                    *self.p2p_cache.write() = Some(fetched.clone());
                    fetched
                }
            };
            snap.p2p = Some(entry.pairs);
            snap.p2p_matrix = Some(entry.matrix);
            snap.topology = Some(entry.topology);
            snap.p2p_meaning = Some(entry.meaning);
        }

        let hist = self.gpu_history();
        if !hist.is_empty() {
            snap.history = Some(hist);
        }
        snap
    }

    fn update_probed_summary_from_gpus(&self, gpus: &[GpuInfo], ts_ms: i64) {
        let count = gpus.len();
        let min_mib = gpus
            .iter()
            .filter_map(|g| g.total_mib.filter(|v| *v > 0.0).map(|v| v as u64))
            .min();
        *self.probed_summary.write() = Some((ts_ms, count, min_mib));
    }

    /// Synchronous live GPU count & min VRAM (MiB).
    ///
    /// Reads the warm hardware cache first; if cold (e.g. during startup before the
    /// first async tick), executes a one-shot `nvidia-smi --query-gpu=memory.total`
    /// probe so callers never fall back to fake `4 x 16 GiB` on 1/2/8-GPU hosts.
    pub fn live_gpu_summary_sync(&self) -> (usize, Option<u64>) {
        {
            let guard = self.cached.read();
            let snap = &guard.1;
            if !snap.gpus.is_empty() {
                let count = snap.gpus.len();
                let min_mib = snap
                    .gpus
                    .iter()
                    .filter_map(|g| g.total_mib.filter(|v| *v > 0.0).map(|v| v as u64))
                    .min();
                return (count, min_mib);
            }
        }

        let now = now_ms();
        {
            if let Some((at, count, min_mib)) = *self.probed_summary.read() {
                if count > 0 || now - at < PROBE_NEG_CACHE_MS {
                    return (count, min_mib);
                }
            }
        }

        let (count, min_mib) = probe_gpu_summary_once();
        *self.probed_summary.write() = Some((now, count, min_mib));
        (count, min_mib)
    }

    pub fn host_gpu_summary(&self) -> (u32, Option<u64>) {
        let (count, min_mib) = self.live_gpu_summary_sync();
        (count as u32, min_mib)
    }
}

/// One-shot synchronous GPU count & min per-GPU VRAM (MiB) probe via `nvidia-smi`.
///
/// Safe against missing driver or hung `nvidia-smi` (bounded by 2.5s timeout).
pub fn probe_gpu_summary_once() -> (usize, Option<u64>) {
    let mut cmd = std::process::Command::new("nvidia-smi");
    cmd.args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let Ok(mut child) = cmd.spawn() else {
        return (0, None);
    };

    let deadline = Instant::now() + Duration::from_millis(2500);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return (0, None);
                }
                let mut stdout = String::new();
                if let Some(mut out) = child.stdout.take() {
                    let _ = out.read_to_string(&mut stdout);
                }
                return parse_gpu_memory_csv(&stdout);
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return (0, None);
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return (0, None);
            }
        }
    }
}

pub fn parse_gpu_memory_csv(stdout: &str) -> (usize, Option<u64>) {
    let mut count = 0usize;
    let mut min_mib: Option<u64> = None;
    for raw_line in stdout.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let first_col = line.split(',').next().unwrap_or(line).trim();
        if let Some(val) = parse_opt_f64(first_col) {
            if val > 0.0 {
                count += 1;
                let mib = val.round() as u64;
                min_mib = Some(min_mib.map_or(mib, |m| m.min(mib)));
            }
        }
    }
    (count, min_mib)
}

/// Locate `libnvidia-api.so.1` honoring `PSTATE_NVAPI_LIB` override and standard Linux paths
/// (including `/usr/lib64/libnvidia-api.so.1`). Non-fatal on non-T10 GPUs (2080Ti / T4 / RTX).
pub fn find_nvapi_lib() -> Option<String> {
    if let Ok(override_path) = std::env::var("PSTATE_NVAPI_LIB") {
        let trimmed = override_path.trim();
        if !trimmed.is_empty() && Path::new(trimmed).exists() {
            return Some(trimmed.to_string());
        }
    }
    NVAPI_CANDIDATES
        .iter()
        .copied()
        .find(|cand| Path::new(cand).exists())
        .map(str::to_string)
}

pub fn read_local_pstate_state() -> Option<Value> {
    let raw = std::fs::read_to_string("/tmp/pstate-state.json").ok()?;
    serde_json::from_str(&raw).ok()
}

pub fn trigger_pstate_p8() -> AppResult<()> {
    let payload = json!({ "action": "p8", "at": now_ms() });
    let bytes = serde_json::to_vec(&payload)
        .map_err(|e| AppError::Internal(format!("序列化 P8 指令失败: {e}")))?;
    crate::config::atomic_write_private(Path::new("/tmp/pstate-command.json"), &bytes)
}

fn parse_opt_f64(raw: &str) -> Option<f64> {
    let s = raw.trim();
    if s.is_empty()
        || s.eq_ignore_ascii_case("n/a")
        || s.eq_ignore_ascii_case("[n/a]")
        || s.eq_ignore_ascii_case("not supported")
        || s.eq_ignore_ascii_case("unknown")
        || s == "-"
    {
        return None;
    }
    s.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_opt_u32(raw: &str) -> Option<u32> {
    parse_opt_f64(raw).filter(|v| *v >= 0.0).map(|v| v as u32)
}

fn parse_opt_str(raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.is_empty()
        || s.eq_ignore_ascii_case("n/a")
        || s.eq_ignore_ascii_case("[n/a]")
        || s.eq_ignore_ascii_case("not supported")
        || s.eq_ignore_ascii_case("unknown")
    {
        return None;
    }
    Some(s.to_string())
}

fn strip_ansi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if chars.peek() == Some(&'[') {
                chars.next();
                for nc in chars.by_ref() {
                    if nc.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn parse_gpu_label(tok: &str) -> Option<u32> {
    let upper = tok.trim().to_ascii_uppercase();
    let rest = upper.strip_prefix("GPU")?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse::<u32>().ok()
}

/// Parse one `nvidia-smi topo` table (`-p2p r`, `-p2p w`, or `-m`) into `(gpu_indices, grid)`.
fn parse_topo_table(text: &str) -> (Vec<u32>, Vec<Vec<String>>) {
    let clean = strip_ansi(text);
    let mut header_gpus: Vec<u32> = Vec::new();
    let mut rows: Vec<(u32, Vec<String>)> = Vec::new();

    for raw_line in clean.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("legend") || lower.contains("legend:") {
            break;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }

        // Header line: GPU0 GPU1 ... (possibly followed by CPU/NUMA columns), or single-GPU header
        let leading_gpus: Vec<u32> = tokens
            .iter()
            .take_while(|t| parse_gpu_label(t).is_some())
            .filter_map(|t| parse_gpu_label(t))
            .collect();
        let is_header = leading_gpus.len() >= 2
            || (leading_gpus.len() == 1
                && (tokens.len() == 1
                    || tokens
                        .get(1)
                        .map(|t| t.eq_ignore_ascii_case("CPU") || t.eq_ignore_ascii_case("NUMA"))
                        .unwrap_or(false)));
        if is_header {
            if header_gpus.is_empty() {
                header_gpus = leading_gpus;
            }
            continue;
        }

        // Data row: first token is GPU<id>, followed by status tokens
        if let Some(row_gpu) = parse_gpu_label(tokens[0]) {
            let cells: Vec<String> = tokens[1..]
                .iter()
                .map(|t| t.trim().to_ascii_uppercase())
                .collect();
            if !cells.is_empty() {
                rows.push((row_gpu, cells));
            }
        }
    }

    let gpus: Vec<u32> = if !rows.is_empty() {
        rows.iter().map(|(id, _)| *id).collect()
    } else {
        header_gpus
    };
    let n = gpus.len();
    let mut grid = vec![vec!["U".to_string(); n]; n];
    for (i, (_, cells)) in rows.into_iter().enumerate() {
        for j in 0..n {
            if let Some(cell) = cells.get(j) {
                grid[i][j] = cell.clone();
            } else if i == j {
                grid[i][j] = "X".to_string();
            }
        }
    }
    (gpus, grid)
}

fn is_switch_or_nvlink_cell(cell: &str) -> bool {
    let u = cell.trim().to_ascii_uppercase();
    u == "PIX" || u == "PXB" || u.starts_with("NV")
}

/// Parse `nvidia-smi topo -p2p r` and `-p2p w` (plus optional `topo -m` and `-p2p p`)
/// into a strongly typed `P2pMatrix` with topology capability flags.
pub fn parse_p2p_matrix(
    read_output: &str,
    write_output: &str,
    matrix_output: Option<&str>,
    pcie_output: Option<&str>,
) -> P2pMatrix {
    let (r_gpus, r_grid) = parse_topo_table(read_output);
    let (w_gpus, w_grid) = parse_topo_table(write_output);
    let (m_gpus, m_grid) = matrix_output
        .map(parse_topo_table)
        .unwrap_or_else(|| (Vec::new(), Vec::new()));

    let gpus = if !r_gpus.is_empty() {
        r_gpus
    } else if !w_gpus.is_empty() {
        w_gpus
    } else {
        m_gpus.clone()
    };
    let n = gpus.len();

    let normalize_grid = |src: Vec<Vec<String>>| -> Vec<Vec<String>> {
        let mut out = vec![vec!["U".to_string(); n]; n];
        for i in 0..n {
            for j in 0..n {
                if let Some(val) = src.get(i).and_then(|row| row.get(j)) {
                    out[i][j] = val.clone();
                } else if i == j {
                    out[i][j] = "X".to_string();
                }
            }
        }
        out
    };

    let read_matrix = normalize_grid(r_grid);
    let write_matrix = normalize_grid(w_grid);

    let pair_p2p = |i: usize, j: usize| -> bool {
        if i == j || i >= n || j >= n {
            return false;
        }
        let r_ij = read_matrix[i][j].eq_ignore_ascii_case("OK");
        let w_ij = write_matrix[i][j].eq_ignore_ascii_case("OK");
        let r_ji = read_matrix[j][i].eq_ignore_ascii_case("OK");
        let w_ji = write_matrix[j][i].eq_ignore_ascii_case("OK");
        r_ij && w_ij && r_ji && w_ji
    };

    let mut all_pairs_p2p = n >= 2;
    for i in 0..n {
        for j in 0..n {
            if i != j && !pair_p2p(i, j) {
                all_pairs_p2p = false;
                break;
            }
        }
        if !all_pairs_p2p {
            break;
        }
    }

    let intra_pair_p2p = if all_pairs_p2p {
        true
    } else if n >= 2 && n % 2 == 0 {
        (0..(n / 2)).all(|k| pair_p2p(2 * k, 2 * k + 1))
    } else {
        false
    };

    let switch_full_mesh = if !all_pairs_p2p || n < 2 {
        false
    } else if m_gpus.len() == n && m_grid.len() == n {
        let mut all_switch = true;
        for i in 0..n {
            for j in 0..n {
                if i != j && !is_switch_or_nvlink_cell(&m_grid[i][j]) {
                    all_switch = false;
                    break;
                }
            }
            if !all_switch {
                break;
            }
        }
        all_switch
    } else {
        true
    };

    let mut raw_topo = BTreeMap::new();
    if !read_output.trim().is_empty() {
        raw_topo.insert("read".to_string(), read_output.to_string());
    }
    if !write_output.trim().is_empty() {
        raw_topo.insert("write".to_string(), write_output.to_string());
    }
    if let Some(m) = matrix_output.filter(|s| !s.trim().is_empty()) {
        raw_topo.insert("matrix".to_string(), m.to_string());
    }
    if let Some(p) = pcie_output.filter(|s| !s.trim().is_empty()) {
        raw_topo.insert("pcie".to_string(), p.to_string());
    }

    P2pMatrix {
        gpus,
        read_matrix,
        write_matrix,
        all_pairs_p2p,
        intra_pair_p2p,
        switch_full_mesh,
        raw_topo,
    }
}

/// Convert a parsed `P2pMatrix` to the legacy `snap.p2p` pair-list JSON representation
/// (`0` = `OK`, otherwise the driver status code string).
pub fn p2p_matrix_to_pairs(matrix: &P2pMatrix) -> Vec<Value> {
    let n = matrix.gpus.len();
    let mut pairs = Vec::with_capacity(n.saturating_mul(n.saturating_sub(1)));
    let cell_val = |s: &str| -> Value {
        if s.eq_ignore_ascii_case("OK") {
            json!(0)
        } else if s.is_empty() || s.eq_ignore_ascii_case("U") {
            Value::Null
        } else {
            json!(s)
        }
    };
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let r = matrix
                .read_matrix
                .get(i)
                .and_then(|row| row.get(j))
                .map(String::as_str)
                .unwrap_or("");
            let w = matrix
                .write_matrix
                .get(i)
                .and_then(|row| row.get(j))
                .map(String::as_str)
                .unwrap_or("");
            pairs.push(json!({
                "source": matrix.gpus[i],
                "target": matrix.gpus[j],
                "read": cell_val(r),
                "write": cell_val(w),
            }));
        }
    }
    pairs
}

async fn run_cmd_timeout(bin: &str, args: &[&str], timeout_ms: u64) -> Option<(i32, String, String)> {
    let fut = Command::new(bin).args(args).output();
    let out = tokio::time::timeout(Duration::from_millis(timeout_ms), fut)
        .await
        .ok()?
        .ok()?;
    let code = out.status.code().unwrap_or(1);
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    Some((code, stdout, stderr))
}

async fn query_p2p_topology() -> CachedP2pEntry {
    let mut topo = serde_json::Map::new();
    let mut outputs: HashMap<&str, String> = HashMap::new();

    for (name, flags) in [
        ("matrix", vec!["topo", "-m"]),
        ("read", vec!["topo", "-p2p", "r"]),
        ("write", vec!["topo", "-p2p", "w"]),
        ("pcie", vec!["topo", "-p2p", "p"]),
    ] {
        let cmd_str = format!("nvidia-smi {}", flags.join(" "));
        let res = run_cmd_timeout("nvidia-smi", &flags, 3000).await;
        let entry = match res {
            Some((code, out, err)) => {
                if code == 0 {
                    outputs.insert(name, out.clone());
                }
                json!({
                    "command": cmd_str,
                    "output": out,
                    "error": err,
                    "exitCode": code,
                })
            }
            None => json!({
                "command": cmd_str,
                "output": "",
                "error": "command timeout or unavailable",
                "exitCode": 1,
            }),
        };
        topo.insert(name.to_string(), entry);
    }

    let read_out = outputs.get("read").map(String::as_str).unwrap_or("");
    let write_out = outputs.get("write").map(String::as_str).unwrap_or("");
    let matrix_out = outputs.get("matrix").map(String::as_str);
    let pcie_out = outputs.get("pcie").map(String::as_str);

    let matrix = parse_p2p_matrix(read_out, write_out, matrix_out, pcie_out);
    let pairs = p2p_matrix_to_pairs(&matrix);

    CachedP2pEntry {
        at_ms: now_ms(),
        matrix,
        pairs,
        topology: Value::Object(topo),
        meaning: "Driver capability status: 0=OK; not a measured bandwidth or proof of engine transport"
            .to_string(),
    }
}

async fn sample_pcie_throughput(
    rt_bin: &Path,
    gpus: &[GpuInfo],
) -> (HashMap<u32, (Option<f64>, Option<f64>)>, String) {
    if gpus.is_empty() {
        return (
            HashMap::new(),
            "nvidia-smi passive sample (RX/TX unavailable)".to_string(),
        );
    }

    // 1. Prefer P8-safe NVML 20ms passive sample via `sm75-rt pcie-throughput --json`
    if rt_bin.exists() {
        if let Some((0, stdout, _)) =
            run_cmd_timeout(&rt_bin.to_string_lossy(), &["pcie-throughput", "--json"], 1500).await
        {
            if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(&stdout) {
                let mut map = HashMap::new();
                for row in arr {
                    if let Some(idx) = row.get("index").and_then(Value::as_u64) {
                        let rx = row.get("rxKBps").and_then(Value::as_f64).filter(|v| *v >= 0.0);
                        let tx = row.get("txKBps").and_then(Value::as_f64).filter(|v| *v >= 0.0);
                        map.insert(idx as u32, (rx, tx));
                    }
                }
                if !map.is_empty() {
                    return (map, "NVML 20ms passive sample (P8-safe)".to_string());
                }
            }
        }
    }

    // 2. Fallback to `nvidia-smi dmon -s t -c 1`
    if let Some((0, stdout, _)) =
        run_cmd_timeout("nvidia-smi", &["dmon", "-s", "t", "-c", "1"], 2500).await
    {
        let map = parse_dmon_throughput(&stdout);
        if !map.is_empty() {
            return (map, "nvidia-smi dmon passive sample".to_string());
        }
    }

    (
        HashMap::new(),
        "nvidia-smi passive sample (RX/TX unavailable)".to_string(),
    )
}

fn parse_dmon_throughput(stdout: &str) -> HashMap<u32, (Option<f64>, Option<f64>)> {
    let mut map = HashMap::new();
    let mut idx_col = 0usize;
    let mut rx_col = 1usize;
    let mut tx_col = 2usize;
    let mut rx_mult = 1024.0f64;
    let mut tx_mult = 1024.0f64;
    let mut saw_header = false;

    for raw_line in stdout.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('#') {
            let tokens: Vec<&str> = rest.trim().split_whitespace().collect();
            let lower: Vec<String> = tokens.iter().map(|t| t.to_ascii_lowercase()).collect();
            if lower.iter().any(|t| t == "rxpci" || t == "txpci") {
                if let Some(i) = lower.iter().position(|t| t == "gpu") {
                    idx_col = i;
                }
                if let Some(i) = lower.iter().position(|t| t == "rxpci") {
                    rx_col = i;
                }
                if let Some(i) = lower.iter().position(|t| t == "txpci") {
                    tx_col = i;
                }
                saw_header = true;
            } else if saw_header {
                let unit_mult = |u: &str| match u.to_ascii_lowercase().as_str() {
                    "gb/s" => 1_048_576.0,
                    "kb/s" => 1.0,
                    _ => 1024.0,
                };
                if let Some(u) = tokens.get(rx_col) {
                    rx_mult = unit_mult(u);
                }
                if let Some(u) = tokens.get(tx_col) {
                    tx_mult = unit_mult(u);
                }
            }
            continue;
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() <= idx_col.max(rx_col).max(tx_col) {
            continue;
        }
        let Some(idx) = parse_opt_u32(cols[idx_col]) else {
            continue;
        };
        let rx = parse_opt_f64(cols[rx_col]).filter(|v| *v >= 0.0).map(|v| v * rx_mult);
        let tx = parse_opt_f64(cols[tx_col]).filter(|v| *v >= 0.0).map(|v| v * tx_mult);
        if rx.is_some() || tx.is_some() {
            map.insert(idx, (rx, tx));
        }
    }
    map
}

pub async fn read_hardware(rt_bin: &Path, p2p: bool) -> HardwareSnapshot {
    let now_sec = (now_ms() as f64) / 1000.0;
    let query_arg = format!("--query-gpu={}", QUERY_FIELDS.join(","));
    let Some((0, stdout, _)) = run_cmd_timeout(
        "nvidia-smi",
        &[&query_arg, "--format=csv,noheader,nounits"],
        3000,
    )
    .await
    else {
        return HardwareSnapshot {
            time: now_sec,
            available: false,
            gpus: Vec::new(),
            pcie_sampling: "nvidia-smi passive sample (RX/TX unavailable)".to_string(),
            unavailable_reason: Some(
                "无法读取 GPU，请检查容器 GPU 挂载和 NVIDIA 驱动。".to_string(),
            ),
            p2p: if p2p { Some(Vec::new()) } else { None },
            p2p_matrix: None,
            topology: if p2p { Some(json!({})) } else { None },
            p2p_meaning: None,
            history: None,
        };
    };

    let mut gpus = Vec::new();
    for raw_line in stdout.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        if cols.len() < QUERY_FIELDS.len() {
            continue;
        }
        let Some(index) = parse_opt_u32(cols[0]) else {
            continue;
        };
        let bdf = parse_opt_str(cols[9]);
        let pcie_gen = parse_opt_u32(cols[12]);
        let pcie_max_gen = parse_opt_u32(cols[13]);
        let pcie_width = parse_opt_u32(cols[14]);
        let pcie_max_width = parse_opt_u32(cols[15]);
        let pcie_link = Some(PcieLinkInfo {
            current_gen: pcie_gen,
            max_gen: pcie_max_gen,
            width: pcie_width,
            max_width: pcie_max_width,
            bdf: bdf.clone(),
        });
        gpus.push(GpuInfo {
            index,
            uuid: parse_opt_str(cols[1]),
            name: parse_opt_str(cols[2]),
            used_mib: parse_opt_f64(cols[3]),
            total_mib: parse_opt_f64(cols[4]),
            util: parse_opt_f64(cols[5]),
            temp: parse_opt_f64(cols[6]),
            power: parse_opt_f64(cols[7]),
            pstate: parse_opt_str(cols[8]),
            bdf,
            core_mhz: parse_opt_f64(cols[10]),
            memory_mhz: parse_opt_f64(cols[11]),
            pcie_gen,
            pcie_max_gen,
            pcie_width,
            pcie_max_width,
            pcie_link,
            rx_kbps: None,
            tx_kbps: None,
        });
    }

    let (pcie_map, pcie_sampling) = sample_pcie_throughput(rt_bin, &gpus).await;
    for gpu in &mut gpus {
        if let Some((rx, tx)) = pcie_map.get(&gpu.index) {
            gpu.rx_kbps = *rx;
            gpu.tx_kbps = *tx;
        }
    }

    let mut snap = HardwareSnapshot {
        time: now_sec,
        available: !gpus.is_empty(),
        gpus,
        pcie_sampling,
        unavailable_reason: None,
        p2p: None,
        p2p_matrix: None,
        topology: None,
        p2p_meaning: None,
        history: None,
    };

    if p2p {
        let entry = query_p2p_topology().await;
        snap.p2p = Some(entry.pairs);
        snap.p2p_matrix = Some(entry.matrix);
        snap.topology = Some(entry.topology);
        snap.p2p_meaning = Some(entry.meaning);
    }

    snap
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_p2p_matrix_switch_full_mesh() {
        let read_out = "\
        \tGPU0\tGPU1\tGPU2\tGPU3\n\
        GPU0\tX\tOK\tOK\tOK\n\
        GPU1\tOK\tX\tOK\tOK\n\
        GPU2\tOK\tOK\tX\tOK\n\
        GPU3\tOK\tOK\tOK\tX\n\
        \n\
        Legend:\n\
          X    = Self\n\
          OK   = Status Ok\n";
        let write_out = read_out;
        let matrix_out = "\
        \tGPU0\tGPU1\tGPU2\tGPU3\tCPU Affinity\n\
        GPU0\tX\tPIX\tPXB\tPXB\t0-15\n\
        GPU1\tPIX\tX\tPXB\tPXB\t0-15\n\
        GPU2\tPXB\tPXB\tX\tPIX\t0-15\n\
        GPU3\tPXB\tPXB\tPIX\tX\t0-15\n";

        let mat = parse_p2p_matrix(read_out, write_out, Some(matrix_out), None);
        assert_eq!(mat.gpus, vec![0, 1, 2, 3]);
        assert!(mat.all_pairs_p2p);
        assert!(mat.intra_pair_p2p);
        assert!(mat.switch_full_mesh);
        assert_eq!(mat.read_matrix[0][1], "OK");
        assert_eq!(mat.write_matrix[2][3], "OK");

        let pairs = p2p_matrix_to_pairs(&mat);
        assert_eq!(pairs.len(), 12);
        assert_eq!(pairs[0]["source"], 0);
        assert_eq!(pairs[0]["target"], 1);
        assert_eq!(pairs[0]["read"], 0);
        assert_eq!(pairs[0]["write"], 0);
    }

    #[test]
    fn test_parse_p2p_matrix_xeon_dual_rc_ns_and_intra_pair() {
        // Case 1: Xeon dual-RC where all pairs are NS
        let all_ns = "\
        \tGPU0\tGPU1\tGPU2\tGPU3\n\
        GPU0\tX\tNS\tNS\tNS\n\
        GPU1\tNS\tX\tNS\tNS\n\
        GPU2\tNS\tNS\tX\tNS\n\
        GPU3\tNS\tNS\tNS\tX\n";
        let mat_ns = parse_p2p_matrix(all_ns, all_ns, None, None);
        assert_eq!(mat_ns.gpus, vec![0, 1, 2, 3]);
        assert!(!mat_ns.all_pairs_p2p);
        assert!(!mat_ns.intra_pair_p2p);
        assert!(!mat_ns.switch_full_mesh);

        let pairs = p2p_matrix_to_pairs(&mat_ns);
        assert_eq!(pairs.len(), 12);
        assert_eq!(pairs[0]["read"], "NS");
        assert_eq!(pairs[0]["write"], "NS");

        // Case 2: Dual-RC where (0,1) and (2,3) have intra-pair P2P OK, cross-socket NS
        let dual_rc = "\
        \tGPU0\tGPU1\tGPU2\tGPU3\n\
        GPU0\tX\tOK\tNS\tNS\n\
        GPU1\tOK\tX\tNS\tNS\n\
        GPU2\tNS\tNS\tX\tOK\n\
        GPU3\tNS\tNS\tOK\tX\n";
        let topo_m = "\
        \tGPU0\tGPU1\tGPU2\tGPU3\n\
        GPU0\tX\tPIX\tSYS\tSYS\n\
        GPU1\tPIX\tX\tSYS\tSYS\n\
        GPU2\tSYS\tSYS\tX\tPIX\n\
        GPU3\tSYS\tSYS\tPIX\tX\n";
        let mat_rc = parse_p2p_matrix(dual_rc, dual_rc, Some(topo_m), None);
        assert!(!mat_rc.all_pairs_p2p);
        assert!(mat_rc.intra_pair_p2p);
        assert!(!mat_rc.switch_full_mesh);
        assert_eq!(mat_rc.read_matrix[0][1], "OK");
        assert_eq!(mat_rc.read_matrix[0][2], "NS");
    }

    #[test]
    fn test_gpu_history_ring_and_memory_csv_parser() {
        let (cnt, min_mib) = parse_gpu_memory_csv("16384\n16384\n");
        assert_eq!(cnt, 2);
        assert_eq!(min_mib, Some(16384));

        let (cnt8, min8) = parse_gpu_memory_csv("24576\n24576\n16384\n24576\n24576\n24576\n24576\n24576\n");
        assert_eq!(cnt8, 8);
        assert_eq!(min8, Some(16384));

        let mon = HardwareMonitor::new(std::path::PathBuf::from("/nonexistent/sm75-rt"));
        let now = now_ms();
        for i in 0..160i64 {
            let gpu = GpuInfo {
                index: 0,
                uuid: None,
                name: Some("Tesla T10".to_string()),
                used_mib: Some(8192.0),
                total_mib: Some(16384.0),
                util: Some(50.0),
                temp: Some(55.0),
                power: Some(120.0),
                pstate: Some("P0".to_string()),
                bdf: Some("00000000:01:00.0".to_string()),
                core_mhz: Some(1500.0),
                memory_mhz: Some(6500.0),
                pcie_gen: Some(3),
                pcie_max_gen: Some(3),
                pcie_width: Some(16),
                pcie_max_width: Some(16),
                pcie_link: Some(PcieLinkInfo {
                    current_gen: Some(3),
                    max_gen: Some(3),
                    width: Some(16),
                    max_width: Some(16),
                    bdf: Some("00000000:01:00.0".to_string()),
                }),
                rx_kbps: Some(1024.0),
                tx_kbps: Some(2048.0),
            };
            mon.record_history_sample(&[gpu], now - (160 - i) * 1000);
        }
        let hist = mon.gpu_history_for(0);
        assert_eq!(hist.len(), GPU_HISTORY_MAX_POINTS);
        assert_eq!(hist.last().unwrap().vram_pct, Some(50.0));
        assert_eq!(hist.last().unwrap().pcie_rx_kbps, Some(1024.0));
    }
}
