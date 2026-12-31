//! Pure-Rust, zero-Python `cuobjdump` PTX/SASS resource auditor (`sm75-rt audit-ptx`).
//!
//! Matches `rt/tests/tier0_gate.py` exactly:
//! - Multi-line accumulation per kernel (`REG`, `SHARED`/`SMEM`, `LOCAL`/`LMEM`, `STACK`).
//! - First-party AOT (`libvllm_sm75_aot.so`): strictly `LOCAL == 0 && STACK == 0`.
//! - Third-party Humming (`libhumming_sm75_aot.so`): strictly `LOCAL == 0 && STACK <= 96`.
//! - Static SMEM `<= 65536 B` (warning above `57344 B` / `56 KiB`; hard fail with `--strict`).
//! - Strict `["sm_75"]` architecture check explicitly rejecting `sm_70` or any non-SM75 cubin.

use clap::Args;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

pub const SM75_MAX_STATIC_SMEM_BYTES: u64 = 65_536;
pub const SM75_SMEM_WARN_BYTES: u64 = 56 * 1024; // 57,344 B
pub const AOT_MAX_LOCAL_BYTES: u64 = 0;
pub const AOT_MAX_STACK_BYTES: u64 = 0;
pub const HUMMING_MAX_LOCAL_BYTES: u64 = 0;
pub const HUMMING_MAX_STACK_BYTES: u64 = 96;

#[derive(Debug, Clone, Args)]
pub struct AuditPtxArgs {
    /// Fail on SMEM warnings (> 56 KiB) and missing default target artifacts.
    #[arg(long, default_value_t = false)]
    pub strict: bool,

    /// Explicit path to first-party `libvllm_sm75_aot.so`.
    #[arg(long, value_name = "PATH")]
    pub aot_so: Option<PathBuf>,

    /// Explicit path to third-party `libhumming_sm75_aot.so`.
    #[arg(long, value_name = "PATH")]
    pub humming_so: Option<PathBuf>,

    /// Emit machine-readable JSON report to stdout.
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuditPolicy {
    pub label: &'static str,
    pub max_local_bytes: u64,
    pub max_stack_bytes: u64,
    pub max_spill_bytes: u64,
    pub max_smem_bytes: u64,
    pub smem_warn_bytes: u64,
    pub fail_on_smem_warn: bool,
}

impl AuditPolicy {
    pub fn first_party_aot(strict: bool) -> Self {
        Self {
            label: "aot",
            max_local_bytes: AOT_MAX_LOCAL_BYTES,
            max_stack_bytes: AOT_MAX_STACK_BYTES,
            max_spill_bytes: AOT_MAX_LOCAL_BYTES + AOT_MAX_STACK_BYTES,
            max_smem_bytes: SM75_MAX_STATIC_SMEM_BYTES,
            smem_warn_bytes: SM75_SMEM_WARN_BYTES,
            fail_on_smem_warn: strict,
        }
    }

    pub fn third_party_humming(strict: bool) -> Self {
        Self {
            label: "humming",
            max_local_bytes: HUMMING_MAX_LOCAL_BYTES,
            max_stack_bytes: HUMMING_MAX_STACK_BYTES,
            max_spill_bytes: HUMMING_MAX_LOCAL_BYTES + HUMMING_MAX_STACK_BYTES,
            max_smem_bytes: SM75_MAX_STATIC_SMEM_BYTES,
            smem_warn_bytes: SM75_SMEM_WARN_BYTES,
            fail_on_smem_warn: strict,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelResourceUsage {
    pub func: String,
    pub reg: u64,
    pub smem: u64,
    pub local: u64,
    pub stack: u64,
}

impl KernelResourceUsage {
    pub fn spill(&self) -> u64 {
        self.local.saturating_add(self.stack)
    }

    fn to_violation_json(&self, reason: &str) -> serde_json::Value {
        serde_json::json!({
            "func": self.func,
            "reason": reason,
            "local_bytes": self.local,
            "stack_bytes": self.stack,
            "spill_bytes": self.spill(),
            "smem_bytes": self.smem,
            "regs": self.reg,
        })
    }

    fn format_short(&self) -> String {
        format!(
            "{} (local_bytes={}, stack_bytes={}, spill_bytes={}, smem_bytes={}, regs={})",
            self.func,
            self.local,
            self.stack,
            self.spill(),
            self.smem,
            self.reg
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElfArchAudit {
    pub passed: bool,
    pub target: String,
    pub archs: Vec<String>,
    pub has_sm_70: bool,
    pub error: Option<String>,
}

impl ElfArchAudit {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "passed": self.passed,
            "target": self.target,
            "archs": self.archs,
            "expected": ["sm_75"],
            "has_sm_70": self.has_sm_70,
            "error": self.error,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceAuditResult {
    pub passed: bool,
    pub target: String,
    pub role: &'static str,
    pub kernel_count: usize,
    pub detected_archs: Vec<String>,
    pub has_sm_70: bool,
    pub max_allowed_local_bytes: u64,
    pub max_allowed_stack_bytes: u64,
    pub max_allowed_spill_bytes: u64,
    pub max_allowed_smem_bytes: u64,
    pub smem_warn_bytes: u64,
    pub max_observed_local_bytes: u64,
    pub max_observed_stack_bytes: u64,
    pub max_observed_spill_bytes: u64,
    pub max_observed_reg: u64,
    pub max_observed_smem_bytes: u64,
    pub local_violations: Vec<KernelResourceUsage>,
    pub stack_violations: Vec<KernelResourceUsage>,
    pub spill_violations: Vec<KernelResourceUsage>,
    pub smem_violations: Vec<KernelResourceUsage>,
    pub smem_warnings: Vec<KernelResourceUsage>,
    pub warnings: Vec<String>,
    pub error: Option<String>,
}

impl ResourceAuditResult {
    pub fn to_json(&self) -> serde_json::Value {
        let map_v = |items: &[KernelResourceUsage], reason: &str| -> Vec<serde_json::Value> {
            items
                .iter()
                .take(20)
                .map(|k| k.to_violation_json(reason))
                .collect()
        };
        serde_json::json!({
            "passed": self.passed,
            "target": self.target,
            "role": self.role,
            "kernel_count": self.kernel_count,
            "detected_archs": self.detected_archs,
            "has_sm_70": self.has_sm_70,
            "max_allowed_local_bytes": self.max_allowed_local_bytes,
            "max_allowed_stack_bytes": self.max_allowed_stack_bytes,
            "max_allowed_spill_bytes": self.max_allowed_spill_bytes,
            "max_allowed_smem_bytes": self.max_allowed_smem_bytes,
            "smem_warn_bytes": self.smem_warn_bytes,
            "max_observed_local_bytes": self.max_observed_local_bytes,
            "max_observed_stack_bytes": self.max_observed_stack_bytes,
            "max_observed_spill_bytes": self.max_observed_spill_bytes,
            "max_observed_reg": self.max_observed_reg,
            "max_observed_smem_bytes": self.max_observed_smem_bytes,
            "local_violation_count": self.local_violations.len(),
            "local_violations": map_v(&self.local_violations, "local_exceeded"),
            "stack_violation_count": self.stack_violations.len(),
            "stack_violations": map_v(&self.stack_violations, "stack_exceeded"),
            "violation_count": self.spill_violations.len(),
            "violations": map_v(&self.spill_violations, "spill_exceeded"),
            "smem_violation_count": self.smem_violations.len(),
            "smem_violations": map_v(&self.smem_violations, "smem_exceeded_65536"),
            "smem_warning_count": self.smem_warnings.len(),
            "smem_warnings": map_v(&self.smem_warnings, "smem_above_warn_threshold"),
            "warnings": self.warnings,
            "error": self.error,
        })
    }
}

fn extract_sm_tokens(line: &str, out: &mut BTreeSet<String>) {
    let lower = line.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut i = 0usize;
    while i + 4 <= bytes.len() {
        if &bytes[i..i + 3] == b"sm_" && bytes[i + 3].is_ascii_digit() {
            let mut end = i + 3;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            out.insert(lower[i..end].to_string());
            i = end;
        } else {
            i += 1;
        }
    }
}

fn is_arch_header_prefix(prefix: &str) -> bool {
    let p = prefix.trim_end();
    if p.ends_with('.') {
        return true;
    }
    let lower = p.to_ascii_lowercase();
    if let Some(before_eq) = lower.strip_suffix('=') {
        return before_eq.trim_end().ends_with("arch");
    }
    let words: Vec<&str> = lower.split_whitespace().collect();
    words.len() >= 2 && words[words.len() - 2] == "code" && words[words.len() - 1] == "for"
}

fn parse_func_line(line: &str) -> Option<String> {
    let trimmed = line.trim_start();
    let rest = trimmed.strip_prefix("Function")?;
    if !rest.starts_with(':') && !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let after = rest.trim_start().strip_prefix(':').unwrap_or(rest).trim_start();
    let name = after
        .split(|c: char| c.is_whitespace() || c == ':')
        .next()
        .unwrap_or("")
        .trim();
    if name.is_empty() {
        None
    } else {
        Some(name.to_string())
    }
}

fn is_section_header_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("fatbin")
        || lower.starts_with("resource usage:")
        || lower.starts_with("common:")
        || lower.starts_with("code for sm_")
    {
        return true;
    }
    if let Some(rest) = lower.strip_prefix("arch") {
        return rest.trim_start().starts_with('=');
    }
    false
}

fn parse_metric_value(token: &str, keys: &[&str]) -> Option<u64> {
    let cleaned = token.trim_matches(|c: char| c == ',' || c == ';' || c == '(' || c == ')');
    for key in keys {
        if let Some(rest) = cleaned.strip_prefix(key) {
            let digits_len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
            if digits_len > 0 {
                return rest[..digits_len].parse::<u64>().ok();
            }
        }
    }
    None
}

fn line_has_metric(line: &str) -> bool {
    line.split_whitespace().any(|tok| {
        parse_metric_value(tok, &["REG:", "SHARED:", "SMEM:", "LOCAL:", "LMEM:", "STACK:"])
            .is_some()
    })
}

/// Extract sorted unique `sm_XX` architecture identifiers from `cuobjdump --list-elf` stdout.
pub fn parse_elf_archs(stdout: &str) -> Vec<String> {
    let mut set = BTreeSet::new();
    for line in stdout.lines() {
        extract_sm_tokens(line, &mut set);
    }
    set.into_iter().collect()
}

/// Extract sorted unique `sm_XX` architecture identifiers from `cuobjdump --dump-resource-usage`
/// headers, ignoring `Function` symbol lines so kernel names like `sm_75_foo` do not pollute results.
pub fn parse_resource_usage_archs(stdout: &str) -> Vec<String> {
    let mut set = BTreeSet::new();
    for line in stdout.lines() {
        if parse_func_line(line).is_some() {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        let bytes = lower.as_bytes();
        let mut i = 0usize;
        while i + 4 <= bytes.len() {
            if &bytes[i..i + 3] == b"sm_" && bytes[i + 3].is_ascii_digit() {
                let mut end = i + 3;
                while end < bytes.len() && bytes[end].is_ascii_digit() {
                    end += 1;
                }
                let prev_ok = i == 0 || is_arch_header_prefix(&lower[..i]);
                let next_ok = end == bytes.len()
                    || (!bytes[end].is_ascii_alphanumeric() && bytes[end] != b'_');
                if prev_ok && next_ok {
                    set.insert(lower[i..end].to_string());
                }
                i = end;
            } else {
                i += 1;
            }
        }
    }
    set.into_iter().collect()
}

/// Parse per-kernel `REG`/`SHARED`/`LOCAL`/`STACK` metrics accumulating across multi-line blocks.
pub fn parse_resource_usage(stdout: &str) -> Vec<KernelResourceUsage> {
    let mut kernels = Vec::new();
    let mut cur_func: Option<String> = None;
    let mut cur_reg = 0u64;
    let mut cur_smem = 0u64;
    let mut cur_local = 0u64;
    let mut cur_stack = 0u64;
    let mut cur_seen = false;

    let flush = |kernels: &mut Vec<KernelResourceUsage>,
                 cur_func: &mut Option<String>,
                 cur_reg: &mut u64,
                 cur_smem: &mut u64,
                 cur_local: &mut u64,
                 cur_stack: &mut u64,
                 cur_seen: &mut bool| {
        if let Some(func) = cur_func.take() {
            if *cur_seen {
                kernels.push(KernelResourceUsage {
                    func,
                    reg: *cur_reg,
                    smem: *cur_smem,
                    local: *cur_local,
                    stack: *cur_stack,
                });
            }
        }
        *cur_reg = 0;
        *cur_smem = 0;
        *cur_local = 0;
        *cur_stack = 0;
        *cur_seen = false;
    };

    for line in stdout.lines() {
        if is_section_header_line(line) {
            flush(
                &mut kernels,
                &mut cur_func,
                &mut cur_reg,
                &mut cur_smem,
                &mut cur_local,
                &mut cur_stack,
                &mut cur_seen,
            );
            continue;
        }
        if let Some(fn_name) = parse_func_line(line) {
            flush(
                &mut kernels,
                &mut cur_func,
                &mut cur_reg,
                &mut cur_smem,
                &mut cur_local,
                &mut cur_stack,
                &mut cur_seen,
            );
            cur_func = Some(fn_name);
            if !line_has_metric(line) {
                continue;
            }
        }
        if cur_func.is_some() && line_has_metric(line) {
            for tok in line.split_whitespace() {
                if let Some(v) = parse_metric_value(tok, &["REG:"]) {
                    cur_reg = cur_reg.max(v);
                    cur_seen = true;
                }
                if let Some(v) = parse_metric_value(tok, &["SHARED:", "SMEM:"]) {
                    cur_smem = cur_smem.max(v);
                    cur_seen = true;
                }
                if let Some(v) = parse_metric_value(tok, &["LOCAL:", "LMEM:"]) {
                    cur_local = cur_local.max(v);
                    cur_seen = true;
                }
                if let Some(v) = parse_metric_value(tok, &["STACK:"]) {
                    cur_stack = cur_stack.max(v);
                    cur_seen = true;
                }
            }
        }
    }

    flush(
        &mut kernels,
        &mut cur_func,
        &mut cur_reg,
        &mut cur_smem,
        &mut cur_local,
        &mut cur_stack,
        &mut cur_seen,
    );
    kernels
}

/// Evaluate `cuobjdump --list-elf` output against the strict `["sm_75"]` policy.
pub fn evaluate_elf_archs(stdout: &str, target: &str) -> ElfArchAudit {
    let archs = parse_elf_archs(stdout);
    let has_sm_70 = archs.iter().any(|a| a == "sm_70");
    let passed = archs.len() == 1 && archs[0] == "sm_75";
    let error = if passed {
        None
    } else if archs.is_empty() {
        Some("no sm_XX ELF objects found in cuobjdump --list-elf output".to_string())
    } else if has_sm_70 {
        Some(format!(
            "expected strictly [\"sm_75\"], got {archs:?} (forbidden sm_70 detected)"
        ))
    } else {
        Some(format!("expected strictly [\"sm_75\"], got {archs:?}"))
    };
    ElfArchAudit {
        passed,
        target: target.to_string(),
        archs,
        has_sm_70,
        error,
    }
}

/// Evaluate `cuobjdump --dump-resource-usage` output against `policy`.
pub fn evaluate_resource_usage(
    stdout: &str,
    target: &str,
    policy: AuditPolicy,
) -> ResourceAuditResult {
    let detected_archs = parse_resource_usage_archs(stdout);
    let has_sm_70 = detected_archs.iter().any(|a| a == "sm_70");
    let arch_mismatch = !detected_archs.is_empty()
        && !(detected_archs.len() == 1 && detected_archs[0] == "sm_75");

    let kernels = parse_resource_usage(stdout);
    if kernels.is_empty() {
        return ResourceAuditResult {
            passed: false,
            target: target.to_string(),
            role: policy.label,
            kernel_count: 0,
            detected_archs,
            has_sm_70,
            max_allowed_local_bytes: policy.max_local_bytes,
            max_allowed_stack_bytes: policy.max_stack_bytes,
            max_allowed_spill_bytes: policy.max_spill_bytes,
            max_allowed_smem_bytes: policy.max_smem_bytes,
            smem_warn_bytes: policy.smem_warn_bytes,
            max_observed_local_bytes: 0,
            max_observed_stack_bytes: 0,
            max_observed_spill_bytes: 0,
            max_observed_reg: 0,
            max_observed_smem_bytes: 0,
            local_violations: Vec::new(),
            stack_violations: Vec::new(),
            spill_violations: Vec::new(),
            smem_violations: Vec::new(),
            smem_warnings: Vec::new(),
            warnings: Vec::new(),
            error: Some("no CUDA kernels parsed from cuobjdump --dump-resource-usage output".to_string()),
        };
    }

    let local_violations: Vec<KernelResourceUsage> = kernels
        .iter()
        .filter(|k| k.local > policy.max_local_bytes)
        .cloned()
        .collect();
    let stack_violations: Vec<KernelResourceUsage> = kernels
        .iter()
        .filter(|k| k.stack > policy.max_stack_bytes)
        .cloned()
        .collect();
    let spill_violations: Vec<KernelResourceUsage> = kernels
        .iter()
        .filter(|k| k.spill() > policy.max_spill_bytes)
        .cloned()
        .collect();
    let smem_violations: Vec<KernelResourceUsage> = kernels
        .iter()
        .filter(|k| k.smem > policy.max_smem_bytes)
        .cloned()
        .collect();
    let smem_warnings: Vec<KernelResourceUsage> = kernels
        .iter()
        .filter(|k| k.smem > policy.smem_warn_bytes && k.smem <= policy.max_smem_bytes)
        .cloned()
        .collect();

    let max_observed_local_bytes = kernels.iter().map(|k| k.local).max().unwrap_or(0);
    let max_observed_stack_bytes = kernels.iter().map(|k| k.stack).max().unwrap_or(0);
    let max_observed_spill_bytes = kernels.iter().map(KernelResourceUsage::spill).max().unwrap_or(0);
    let max_observed_reg = kernels.iter().map(|k| k.reg).max().unwrap_or(0);
    let max_observed_smem_bytes = kernels.iter().map(|k| k.smem).max().unwrap_or(0);

    let sample_fmt = |items: &[KernelResourceUsage]| -> String {
        items
            .iter()
            .take(3)
            .map(KernelResourceUsage::format_short)
            .collect::<Vec<_>>()
            .join("; ")
    };

    let mut warnings = Vec::new();
    if !smem_warnings.is_empty() {
        warnings.push(format!(
            "{} kernel(s) exceeded static SMEM warning threshold {} B (max_smem={} B): {}",
            smem_warnings.len(),
            policy.smem_warn_bytes,
            max_observed_smem_bytes,
            sample_fmt(&smem_warnings)
        ));
    }

    let mut errors = Vec::new();
    if arch_mismatch {
        let suffix = if has_sm_70 {
            " (forbidden sm_70 detected)"
        } else {
            ""
        };
        errors.push(format!(
            "resource-usage arch mismatch: expected [\"sm_75\"], got {detected_archs:?}{suffix}"
        ));
    }
    if !local_violations.is_empty() {
        errors.push(format!(
            "{} kernel(s) exceeded LOCAL <= {} B (max_local={} B): {}",
            local_violations.len(),
            policy.max_local_bytes,
            max_observed_local_bytes,
            sample_fmt(&local_violations)
        ));
    }
    if !stack_violations.is_empty() {
        errors.push(format!(
            "{} kernel(s) exceeded STACK <= {} B (max_stack={} B): {}",
            stack_violations.len(),
            policy.max_stack_bytes,
            max_observed_stack_bytes,
            sample_fmt(&stack_violations)
        ));
    }
    if !spill_violations.is_empty() {
        errors.push(format!(
            "{} kernel(s) exceeded LOCAL+STACK <= {} B (max_spill={} B): {}",
            spill_violations.len(),
            policy.max_spill_bytes,
            max_observed_spill_bytes,
            sample_fmt(&spill_violations)
        ));
    }
    if !smem_violations.is_empty() {
        errors.push(format!(
            "{} kernel(s) exceeded static SMEM <= {} B (max_smem={} B): {}",
            smem_violations.len(),
            policy.max_smem_bytes,
            max_observed_smem_bytes,
            sample_fmt(&smem_violations)
        ));
    }
    if policy.fail_on_smem_warn && !smem_warnings.is_empty() {
        errors.push(format!(
            "{} kernel(s) exceeded strict SMEM warning limit <= {} B (max_smem={} B): {}",
            smem_warnings.len(),
            policy.smem_warn_bytes,
            max_observed_smem_bytes,
            sample_fmt(&smem_warnings)
        ));
    }

    let passed = errors.is_empty();
    let error = if passed {
        None
    } else {
        Some(errors.join(" | "))
    };

    ResourceAuditResult {
        passed,
        target: target.to_string(),
        role: policy.label,
        kernel_count: kernels.len(),
        detected_archs,
        has_sm_70,
        max_allowed_local_bytes: policy.max_local_bytes,
        max_allowed_stack_bytes: policy.max_stack_bytes,
        max_allowed_spill_bytes: policy.max_spill_bytes,
        max_allowed_smem_bytes: policy.max_smem_bytes,
        smem_warn_bytes: policy.smem_warn_bytes,
        max_observed_local_bytes,
        max_observed_stack_bytes,
        max_observed_spill_bytes,
        max_observed_reg,
        max_observed_smem_bytes,
        local_violations,
        stack_violations,
        spill_violations,
        smem_violations,
        smem_warnings,
        warnings,
        error,
    }
}

fn find_default_so(candidates: &[&str]) -> Option<PathBuf> {
    candidates.iter().map(PathBuf::from).find(|p| p.is_file())
}

fn resolve_humming_env_path(
    primary: Option<&Path>,
    legacy_fallback: Option<&Path>,
) -> Option<PathBuf> {
    for cand in [primary, legacy_fallback].into_iter().flatten() {
        if !cand.as_os_str().is_empty() && cand.is_file() {
            return Some(cand.to_path_buf());
        }
    }
    None
}

fn discover_targets(args: &AuditPtxArgs) -> (Option<PathBuf>, Option<PathBuf>) {
    let aot = args.aot_so.clone().or_else(|| {
        std::env::var_os("SM75_AOT_LIB_PATH")
            .map(PathBuf::from)
            .filter(|p| p.is_file())
            .or_else(|| {
                find_default_so(&[
                    "/usr/local/lib/libvllm_sm75_aot.so",
                    "libvllm_sm75_aot.so",
                    "rt/build/libvllm_sm75_aot.so",
                    "/work/libvllm_sm75_aot.so",
                    "/work/rt/build/libvllm_sm75_aot.so",
                    "/opt/sm75-rt/lib/libvllm_sm75_aot.so",
                ])
            })
    });
    let humming_primary = std::env::var_os("SM75_HUMMING_LIB_PATH").map(PathBuf::from);
    let humming_legacy = std::env::var_os("SM75_HUMMING_AOT_LIB_PATH").map(PathBuf::from);
    let humming = args.humming_so.clone().or_else(|| {
        resolve_humming_env_path(humming_primary.as_deref(), humming_legacy.as_deref()).or_else(
            || {
                if let Some(ref aot_path) = aot {
                    if let Some(parent) = aot_path.parent() {
                        let sibling = parent.join("libhumming_sm75_aot.so");
                        if sibling.is_file() {
                            return Some(sibling);
                        }
                    }
                }
                find_default_so(&[
                    "/usr/local/lib/libhumming_sm75_aot.so",
                    "libhumming_sm75_aot.so",
                    "rt/build/libhumming_sm75_aot.so",
                    "/work/libhumming_sm75_aot.so",
                    "/work/rt/build/libhumming_sm75_aot.so",
                    "/opt/sm75-rt/lib/libhumming_sm75_aot.so",
                ])
            },
        )
    });
    (aot, humming)
}

fn resolve_cuobjdump() -> &'static str {
    for cand in [
        "/usr/local/bin/cuobjdump",
        "/usr/local/cuda/bin/cuobjdump",
        "/usr/bin/cuobjdump",
    ] {
        if Path::new(cand).is_file() {
            return cand;
        }
    }
    "cuobjdump"
}

fn run_cuobjdump(flag: &str, path: &Path) -> Result<String, String> {
    let bin = resolve_cuobjdump();
    let out = Command::new(bin)
        .arg(flag)
        .arg(path)
        .output()
        .map_err(|e| format!("failed to invoke {bin} {flag} {}: {e}", path.display()))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(format!(
            "cuobjdump {flag} {} exited with {}: {stderr}",
            path.display(),
            out.status
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn audit_single_so(path: &Path, policy: AuditPolicy) -> (ElfArchAudit, ResourceAuditResult) {
    let target = path.display().to_string();
    if !path.is_file() {
        let err = format!("file not found: {target}");
        let elf = ElfArchAudit {
            passed: false,
            target: target.clone(),
            archs: Vec::new(),
            has_sm_70: false,
            error: Some(err.clone()),
        };
        let res = ResourceAuditResult {
            passed: false,
            target,
            role: policy.label,
            kernel_count: 0,
            detected_archs: Vec::new(),
            has_sm_70: false,
            max_allowed_local_bytes: policy.max_local_bytes,
            max_allowed_stack_bytes: policy.max_stack_bytes,
            max_allowed_spill_bytes: policy.max_spill_bytes,
            max_allowed_smem_bytes: policy.max_smem_bytes,
            smem_warn_bytes: policy.smem_warn_bytes,
            max_observed_local_bytes: 0,
            max_observed_stack_bytes: 0,
            max_observed_spill_bytes: 0,
            max_observed_reg: 0,
            max_observed_smem_bytes: 0,
            local_violations: Vec::new(),
            stack_violations: Vec::new(),
            spill_violations: Vec::new(),
            smem_violations: Vec::new(),
            smem_warnings: Vec::new(),
            warnings: Vec::new(),
            error: Some(err),
        };
        return (elf, res);
    }

    let elf = match run_cuobjdump("--list-elf", path) {
        Ok(stdout) => evaluate_elf_archs(&stdout, &target),
        Err(e) => ElfArchAudit {
            passed: false,
            target: target.clone(),
            archs: Vec::new(),
            has_sm_70: false,
            error: Some(e),
        },
    };

    let res = match run_cuobjdump("--dump-resource-usage", path) {
        Ok(stdout) => evaluate_resource_usage(&stdout, &target, policy),
        Err(e) => ResourceAuditResult {
            passed: false,
            target,
            role: policy.label,
            kernel_count: 0,
            detected_archs: Vec::new(),
            has_sm_70: false,
            max_allowed_local_bytes: policy.max_local_bytes,
            max_allowed_stack_bytes: policy.max_stack_bytes,
            max_allowed_spill_bytes: policy.max_spill_bytes,
            max_allowed_smem_bytes: policy.max_smem_bytes,
            smem_warn_bytes: policy.smem_warn_bytes,
            max_observed_local_bytes: 0,
            max_observed_stack_bytes: 0,
            max_observed_spill_bytes: 0,
            max_observed_reg: 0,
            max_observed_smem_bytes: 0,
            local_violations: Vec::new(),
            stack_violations: Vec::new(),
            spill_violations: Vec::new(),
            smem_violations: Vec::new(),
            smem_warnings: Vec::new(),
            warnings: Vec::new(),
            error: Some(e),
        },
    };
    (elf, res)
}

pub fn run_audit_ptx(args: &AuditPtxArgs) -> ExitCode {
    let (aot_path, humming_path) = discover_targets(args);
    let mut artifacts = Vec::new();
    let mut all_passed = true;
    let mut top_errors = Vec::new();

    if let Some(ref p) = aot_path {
        let (elf, res) = audit_single_so(p, AuditPolicy::first_party_aot(args.strict));
        let ok = elf.passed && res.passed;
        all_passed &= ok;
        artifacts.push((elf, res));
    } else if args.strict {
        all_passed = false;
        top_errors.push("libvllm_sm75_aot.so not found (pass --aot-so)".to_string());
    }

    if let Some(ref p) = humming_path {
        let (elf, res) = audit_single_so(p, AuditPolicy::third_party_humming(args.strict));
        let ok = elf.passed && res.passed;
        all_passed &= ok;
        artifacts.push((elf, res));
    } else if args.strict {
        all_passed = false;
        top_errors.push("libhumming_sm75_aot.so not found (pass --humming-so)".to_string());
    }

    if artifacts.is_empty() && top_errors.is_empty() {
        all_passed = false;
        top_errors.push(
            "no .so artifacts found to audit; pass --aot-so <PATH> and/or --humming-so <PATH>"
                .to_string(),
        );
    }

    if args.json {
        let artifact_json: Vec<serde_json::Value> = artifacts
            .iter()
            .map(|(elf, res)| {
                serde_json::json!({
                    "passed": elf.passed && res.passed,
                    "role": res.role,
                    "target": res.target,
                    "elf_arch": elf.to_json(),
                    "resource_usage": res.to_json(),
                })
            })
            .collect();
        let report = serde_json::json!({
            "command": "audit-ptx",
            "strict": args.strict,
            "passed": all_passed,
            "artifacts": artifact_json,
            "errors": top_errors,
        });
        match serde_json::to_string_pretty(&report) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("failed to serialize audit-ptx JSON: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        println!(
            "sm75-rt audit-ptx (strict={}): {}",
            args.strict,
            if all_passed { "PASS" } else { "FAIL" }
        );
        for (elf, res) in &artifacts {
            let status = if elf.passed && res.passed { "PASS" } else { "FAIL" };
            println!(
                "  [{status}] {} ({}) archs={:?} kernels={} max_local={}B max_stack={}B max_smem={}B max_reg={}",
                res.role,
                res.target,
                elf.archs,
                res.kernel_count,
                res.max_observed_local_bytes,
                res.max_observed_stack_bytes,
                res.max_observed_smem_bytes,
                res.max_observed_reg
            );
            if let Some(ref e) = elf.error {
                println!("    elf error: {e}");
            }
            if let Some(ref e) = res.error {
                println!("    resource error: {e}");
            }
            for w in &res.warnings {
                println!("    warn: {w}");
            }
        }
        for e in &top_errors {
            println!("  error: {e}");
        }
    }

    if all_passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_multiline_cuobjdump_blocks_and_enforces_aot_vs_humming_policies() {
        let sample = "\
Fatbin elf code:
arch = sm_75
code for sm_75
  Function : _Z10sm75_good_v1
    REG:64 STACK:0
    SHARED:28672 LOCAL:0
  Function : _Z14sm75_humming_ok
    REG:128 STACK:64
    SHARED:49152 LOCAL:0
  Function : _Z15sm_70_name_only
    REG:32 STACK:0 SHARED:0 LOCAL:0
";
        let archs = parse_resource_usage_archs(sample);
        assert_eq!(archs, vec!["sm_75".to_string()]);

        let kernels = parse_resource_usage(sample);
        assert_eq!(kernels.len(), 3);
        assert_eq!(kernels[0].smem, 28_672);
        assert_eq!(kernels[1].stack, 64);
        assert_eq!(kernels[1].local, 0);

        // First-party AOT MUST reject STACK:64.
        let aot_eval = evaluate_resource_usage(sample, "libvllm_sm75_aot.so", AuditPolicy::first_party_aot(false));
        assert!(!aot_eval.passed);
        assert_eq!(aot_eval.stack_violations.len(), 1);

        // Third-party Humming allows LOCAL=0 && STACK<=96.
        let hum_eval = evaluate_resource_usage(sample, "libhumming_sm75_aot.so", AuditPolicy::third_party_humming(false));
        assert!(hum_eval.passed);
        assert_eq!(hum_eval.max_observed_stack_bytes, 64);
    }

    #[test]
    fn rejects_sm_70_local_spill_and_strict_smem_warn() {
        let elf_bad = "ELF file    1: kernel.1.sm_70.cubin\nELF file    2: kernel.2.sm_75.cubin\n";
        let elf_eval = evaluate_elf_archs(elf_bad, "bad.so");
        assert!(!elf_eval.passed);
        assert!(elf_eval.has_sm_70);

        let elf_ok = "ELF file    1: kernel.1.sm_75.cubin\n";
        assert!(evaluate_elf_archs(elf_ok, "ok.so").passed);

        let warn_dump = "\
arch = sm_75
Function: big_smem_kernel
  REG:64 STACK:0 SHARED:60000 LOCAL:0
";
        assert!(evaluate_resource_usage(warn_dump, "a.so", AuditPolicy::first_party_aot(false)).passed);
        let strict_res = evaluate_resource_usage(warn_dump, "a.so", AuditPolicy::first_party_aot(true));
        assert!(!strict_res.passed);
        assert_eq!(strict_res.smem_warnings.len(), 1);

        let over_dump = "\
arch = sm_75
Function: huge_smem_and_local
  REG:64 STACK:0 SHARED:70000 LOCAL:16
";
        let over_res = evaluate_resource_usage(over_dump, "b.so", AuditPolicy::third_party_humming(false));
        assert!(!over_res.passed);
        assert_eq!(over_res.local_violations.len(), 1);
        assert_eq!(over_res.smem_violations.len(), 1);

        // Verify unified SM75_HUMMING_LIB_PATH primary + SM75_HUMMING_AOT_LIB_PATH fallback.
        let p_primary = std::env::temp_dir().join(format!(
            "sm75_humming_primary_{}.so",
            std::process::id()
        ));
        let p_legacy = std::env::temp_dir().join(format!(
            "sm75_humming_legacy_{}.so",
            std::process::id()
        ));
        std::fs::write(&p_primary, b"primary").unwrap();
        std::fs::write(&p_legacy, b"legacy").unwrap();
        assert_eq!(
            resolve_humming_env_path(Some(&p_primary), Some(&p_legacy)).as_deref(),
            Some(p_primary.as_path())
        );
        assert_eq!(
            resolve_humming_env_path(None, Some(&p_legacy)).as_deref(),
            Some(p_legacy.as_path())
        );
        let _ = std::fs::remove_file(&p_primary);
        let _ = std::fs::remove_file(&p_legacy);
    }
}
