use crate::config::{now_ms, sha256_hex, AppError, AppResult, ConsoleConfig};
use crate::db::{ConsoleSettings, Db};
use crate::rt_schema::DEFAULT_PACK_CACHE_DIR;
use crate::sse::SseHub;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, UNIX_EPOCH};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;

pub const DEFAULT_MODEL_SOURCE: &str = "modelscope";
pub const DEFAULT_SEARCH_PAGE_SIZE: usize = 12;
pub const MAX_SEARCH_PAGE_SIZE: usize = 50;
pub const MAX_SEARCH_PAGE: usize = 50;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResolvedModelRoots {
    pub modelscope_models_dir: String,
    pub huggingface_models_dir: String,
    pub scanned_roots: Vec<String>,
    pub pack_cache_dir: String,
}

fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn trim_trailing_seps(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed == "/" {
        return PathBuf::from("/");
    }
    let cleaned = trimmed.trim_end_matches(['/', '\\']);
    if cleaned.is_empty() {
        PathBuf::from(trimmed)
    } else {
        PathBuf::from(cleaned)
    }
}

fn resolve_modelscope_models_dir_with(
    settings: &ConsoleSettings,
    ms_cache_env: Option<&str>,
    home_env: Option<&str>,
) -> PathBuf {
    if let Some(raw) = ms_cache_env.map(str::trim).filter(|s| !s.is_empty()) {
        let p = trim_trailing_seps(raw);
        let is_hub_models = p.file_name() == Some(OsStr::new("models"))
            && p.parent().and_then(|par| par.file_name()) == Some(OsStr::new("hub"));
        if is_hub_models {
            return p;
        }
        if p.file_name() == Some(OsStr::new("hub")) {
            return p.join("models");
        }
        return p.join("hub").join("models");
    }

    let root_ms = Path::new("/root/.cache/modelscope");
    if root_ms.exists() {
        return root_ms.join("hub").join("models");
    }
    if let Some(home) = home_env.map(str::trim).filter(|s| !s.is_empty()) {
        let home_ms = PathBuf::from(home).join(".cache").join("modelscope");
        if home_ms.exists() {
            return home_ms.join("hub").join("models");
        }
    }
    PathBuf::from(&settings.model_root).join("modelscope")
}

fn resolve_huggingface_models_dir_with(
    settings: &ConsoleSettings,
    hf_home_env: Option<&str>,
    home_env: Option<&str>,
) -> PathBuf {
    if let Some(raw) = hf_home_env.map(str::trim).filter(|s| !s.is_empty()) {
        let p = trim_trailing_seps(raw);
        if p.file_name() == Some(OsStr::new("models")) {
            return p;
        }
        return p.join("models");
    }

    let root_hf = Path::new("/root/.cache/huggingface");
    if root_hf.exists() {
        return root_hf.join("models");
    }
    if let Some(home) = home_env.map(str::trim).filter(|s| !s.is_empty()) {
        let home_hf = PathBuf::from(home).join(".cache").join("huggingface");
        if home_hf.exists() {
            return home_hf.join("models");
        }
    }
    PathBuf::from(&settings.model_root).join("huggingface")
}

fn collect_hf_hub_cache_dirs_with(
    hf_hub_cache_env: Option<&str>,
    hf_home_env: Option<&str>,
    home_env: Option<&str>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push = |p: PathBuf| {
        if !p.as_os_str().is_empty() && !dirs.contains(&p) {
            dirs.push(p);
        }
    };
    if let Some(raw) = hf_hub_cache_env.map(str::trim).filter(|s| !s.is_empty()) {
        push(trim_trailing_seps(raw));
    }
    if let Some(raw) = hf_home_env.map(str::trim).filter(|s| !s.is_empty()) {
        push(trim_trailing_seps(raw).join("hub"));
    }
    push(PathBuf::from("/root/.cache/huggingface/hub"));
    if let Some(home) = home_env.map(str::trim).filter(|s| !s.is_empty()) {
        push(PathBuf::from(home).join(".cache").join("huggingface").join("hub"));
    }
    dirs
}

pub fn resolve_model_roots(
    settings: &ConsoleSettings,
    active_pack_dir: Option<&str>,
) -> ResolvedModelRoots {
    let ms_env = env_non_empty("MODELSCOPE_CACHE");
    let hf_home_env = env_non_empty("HF_HOME");
    let hf_hub_env = env_non_empty("HF_HUB_CACHE");
    let home_env = env_non_empty("HOME");

    let ms_dir = resolve_modelscope_models_dir_with(
        settings,
        ms_env.as_deref(),
        home_env.as_deref(),
    );
    let hf_dir = resolve_huggingface_models_dir_with(
        settings,
        hf_home_env.as_deref(),
        home_env.as_deref(),
    );
    let pack_cache_dir = active_pack_dir
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| env_non_empty("SM75_PACK_CACHE_DIR"))
        .unwrap_or_else(|| DEFAULT_PACK_CACHE_DIR.to_string());

    let mut scanned_roots: Vec<String> = Vec::new();
    let mut seen_canon: HashSet<PathBuf> = HashSet::new();
    let mut seen_raw: HashSet<String> = HashSet::new();
    let mut push_root = |p: &Path, require_exists: bool| {
        if p.as_os_str().is_empty() {
            return;
        }
        if let Ok(canon) = fs::canonicalize(p) {
            if canon.is_dir() && seen_canon.insert(canon.clone()) {
                let s = canon.to_string_lossy().to_string();
                seen_raw.insert(s.clone());
                scanned_roots.push(s);
            }
        } else if !require_exists {
            let s = p.to_string_lossy().to_string();
            if seen_raw.insert(s.clone()) {
                scanned_roots.push(s);
            }
        }
    };

    push_root(&ms_dir, false);
    push_root(Path::new("/root/.cache/modelscope/hub/models"), true);
    push_root(Path::new("/root/.cache/modelscope/hub"), true);
    push_root(&hf_dir, false);
    for hub in collect_hf_hub_cache_dirs_with(
        hf_hub_env.as_deref(),
        hf_home_env.as_deref(),
        home_env.as_deref(),
    ) {
        push_root(&hub, true);
    }
    if !settings.model_root.trim().is_empty() {
        push_root(Path::new(&settings.model_root), false);
    }
    if let Ok(extra) = std::env::var("SM75_EXTRA_MODEL_ROOTS") {
        for p in std::env::split_paths(&extra) {
            if !p.as_os_str().is_empty() {
                push_root(&p, true);
            }
        }
    }

    ResolvedModelRoots {
        modelscope_models_dir: ms_dir.to_string_lossy().to_string(),
        huggingface_models_dir: hf_dir.to_string_lossy().to_string(),
        scanned_roots,
        pack_cache_dir,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelEntry {
    pub id: String,
    pub name: String,
    pub path: String,
    pub format: String,
    pub model_type: Option<String>,
    pub arch_hint: Option<String>,
    pub architectures: Vec<String>,
    pub has_vision: bool,
    pub context: Option<u64>,
    #[serde(rename = "weightGiB")]
    pub weight_gib: Option<f64>,
    #[serde(rename = "diskGiB")]
    pub disk_gib: Option<f64>,
    pub size_bytes: Option<u64>,
    pub weight_bytes: Option<u64>,
    pub role: String,
    pub source: String,
}

fn inspect_model_dir(
    dir: &Path,
    real: &Path,
    name_hint: Option<&str>,
    role_hint: &str,
    source: &str,
) -> Option<ModelEntry> {
    let config_path = real.join("config.json");
    if !real.is_dir() || !config_path.is_file() {
        return None;
    }
    let raw = fs::read_to_string(&config_path).ok()?;
    let cfg_json: Value = serde_json::from_str(&raw).ok()?;

    let id = sha256_hex(real.to_string_lossy().as_bytes())[..16].to_string();
    let name = name_hint
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| real.file_name().and_then(|s| s.to_str()).map(str::to_string))
        .unwrap_or_else(|| id.clone());
    let format = detect_model_format(&cfg_json, real);
    let model_type = cfg_json
        .get("model_type")
        .and_then(Value::as_str)
        .map(str::to_string);
    let architectures: Vec<String> = cfg_json
        .get("architectures")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let arch_hint = detect_arch_hint(&cfg_json, real, &architectures);
    let has_vision = detect_has_vision(&cfg_json, &architectures);
    let context = detect_context_length(&cfg_json);
    let role = if is_draft_config(&cfg_json) {
        "draft".to_string()
    } else {
        role_hint.to_string()
    };
    let (size_bytes, weight_bytes, disk_gib, weight_gib) = measure_model_disk_usage(real);

    Some(ModelEntry {
        id,
        name,
        path: dir.to_string_lossy().to_string(),
        format,
        model_type,
        arch_hint,
        architectures,
        has_vision,
        context,
        weight_gib,
        disk_gib,
        size_bytes,
        weight_bytes,
        role,
        source: source.to_string(),
    })
}

fn is_skipped_scan_dir(name: &str) -> bool {
    name.starts_with('.')
        || matches!(
            name,
            ".sdk-cache" | ".locks" | ".git" | ".sm75pack_cache" | "blobs" | "refs"
        )
}

fn walk_model_dir<F>(dir: &Path, depth: u8, max_depth: u8, source: &str, try_add: &mut F)
where
    F: FnMut(&Path, Option<&str>, &str, &str),
{
    if !dir.is_dir() {
        return;
    }
    if dir.join("config.json").is_file() {
        try_add(dir, None, "main", source);
        return;
    }
    if depth >= max_depth {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for ent in entries.flatten() {
        let p = ent.path();
        if !p.is_dir() {
            continue;
        }
        let name = ent.file_name().to_string_lossy().to_string();
        if is_skipped_scan_dir(&name) || name.starts_with("models--") {
            continue;
        }
        walk_model_dir(&p, depth + 1, max_depth, source, try_add);
    }
}

fn scan_hf_hub_cache_dir<F>(hub_dir: &Path, try_add: &mut F)
where
    F: FnMut(&Path, Option<&str>, &str, &str),
{
    if !hub_dir.is_dir() {
        return;
    }
    let Ok(entries) = fs::read_dir(hub_dir) else {
        return;
    };
    for ent in entries.flatten() {
        let p = ent.path();
        if !p.is_dir() {
            continue;
        }
        let Some(dir_name) = ent.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let Some(rest) = dir_name.strip_prefix("models--") else {
            continue;
        };
        let clean_name = rest.replace("--", "/");
        if clean_name.is_empty() {
            continue;
        }
        let snapshots_dir = p.join("snapshots");
        if !snapshots_dir.is_dir() {
            continue;
        }

        // 1. Prefer `refs/main` pointer if present and valid
        let ref_main = p.join("refs").join("main");
        if ref_main.is_file() {
            if let Ok(rev_raw) = fs::read_to_string(&ref_main) {
                let rev = rev_raw.trim();
                if !rev.is_empty()
                    && !rev.contains('/')
                    && !rev.contains('\\')
                    && !rev.contains("..")
                {
                    let snap = snapshots_dir.join(rev);
                    if snap.is_dir() && snap.join("config.json").is_file() {
                        try_add(&snap, Some(&clean_name), "main", "huggingface");
                        continue;
                    }
                }
            }
        }

        // 2. Fallback: pick latest snapshot containing `config.json`
        let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
        if let Ok(snaps) = fs::read_dir(&snapshots_dir) {
            for snap_ent in snaps.flatten() {
                let sp = snap_ent.path();
                if sp.is_dir() && sp.join("config.json").is_file() {
                    let mtime = fs::metadata(&sp)
                        .and_then(|m| m.modified())
                        .unwrap_or(UNIX_EPOCH);
                    let replace = match &best {
                        None => true,
                        Some((cur_t, _)) => mtime > *cur_t,
                    };
                    if replace {
                        best = Some((mtime, sp));
                    }
                }
            }
        }
        if let Some((_, snap_path)) = best {
            try_add(&snap_path, Some(&clean_name), "main", "huggingface");
        }
    }
}

fn try_add_found(
    found: &mut HashMap<PathBuf, ModelEntry>,
    dir: &Path,
    name_hint: Option<&str>,
    role_hint: &str,
    source: &str,
) {
    let Ok(real) = fs::canonicalize(dir) else {
        return;
    };
    if let Some(entry) = inspect_model_dir(dir, &real, name_hint, role_hint, source) {
        found.entry(real).or_insert(entry);
    }
}

fn walk_unique_model_root(
    dir: &Path,
    max_depth: u8,
    source: &str,
    scanned_dirs: &mut HashSet<PathBuf>,
    found: &mut HashMap<PathBuf, ModelEntry>,
) {
    if let Ok(canon) = fs::canonicalize(dir) {
        if canon.is_dir() && scanned_dirs.insert(canon.clone()) {
            walk_model_dir(&canon, 0, max_depth, source, &mut |d, n, r, s| {
                try_add_found(found, d, n, r, s);
            });
        }
    }
}

pub fn scan_local_models(db: &Db, cfg: &ConsoleConfig) -> AppResult<Vec<ModelEntry>> {
    let settings = db.get_settings(&cfg.root_dir)?;
    let roots = resolve_model_roots(&settings, None);
    let mut found: HashMap<PathBuf, ModelEntry> = HashMap::new();

    // 1. Paths referenced by profiles
    if let Ok(profiles) = db.list_profiles() {
        for p in profiles {
            if !p.rt_config.model_path.is_empty() {
                try_add_found(&mut found, Path::new(&p.rt_config.model_path), None, "main", "profile");
            }
            if !p.rt_config.draft_model.is_empty() {
                try_add_found(&mut found, Path::new(&p.rt_config.draft_model), None, "draft", "profile");
            }
        }
    }

    // 2. Registered local models in kv_settings (both native and legacy migrated records)
    for prefix in ["model:", "legacy:model:"] {
        if let Ok(registered) = db.list_kv_prefix(prefix) {
            for (_, val) in registered {
                if let Some(p) = val.get("path").and_then(Value::as_str) {
                    let name = val.get("name").and_then(Value::as_str);
                    let role = val.get("role").and_then(Value::as_str).unwrap_or("main");
                    try_add_found(&mut found, Path::new(p), name, role, "registered");
                }
            }
        }
    }

    // 3. Scan deduplicated canonicalized model roots (ModelScope, HuggingFace, model_root, extras)
    let mut scanned_dirs: HashSet<PathBuf> = HashSet::new();
    walk_unique_model_root(
        Path::new(&roots.modelscope_models_dir),
        3,
        "modelscope",
        &mut scanned_dirs,
        &mut found,
    );
    walk_unique_model_root(
        Path::new("/root/.cache/modelscope/hub/models"),
        3,
        "modelscope",
        &mut scanned_dirs,
        &mut found,
    );
    walk_unique_model_root(
        Path::new("/root/.cache/modelscope/hub"),
        3,
        "modelscope",
        &mut scanned_dirs,
        &mut found,
    );
    walk_unique_model_root(
        Path::new(&roots.huggingface_models_dir),
        3,
        "huggingface",
        &mut scanned_dirs,
        &mut found,
    );

    // 4. Scan HuggingFace hub snapshot caches (`models--<org>--<repo>/refs/main -> snapshots/<rev>`)
    let hf_hub_env = env_non_empty("HF_HUB_CACHE");
    let hf_home_env = env_non_empty("HF_HOME");
    let home_env = env_non_empty("HOME");
    let mut scanned_hubs: HashSet<PathBuf> = HashSet::new();
    for hub in collect_hf_hub_cache_dirs_with(
        hf_hub_env.as_deref(),
        hf_home_env.as_deref(),
        home_env.as_deref(),
    ) {
        if let Ok(canon) = fs::canonicalize(&hub) {
            if canon.is_dir() && scanned_hubs.insert(canon.clone()) {
                scan_hf_hub_cache_dir(&canon, &mut |d, n, r, s| {
                    try_add_found(&mut found, d, n, r, s);
                });
            }
        }
    }

    // 5. Configured `settings.model_root` (up to 3 levels deep) + `SM75_EXTRA_MODEL_ROOTS`
    walk_unique_model_root(
        Path::new(&settings.model_root),
        3,
        "local",
        &mut scanned_dirs,
        &mut found,
    );
    if let Ok(extra) = std::env::var("SM75_EXTRA_MODEL_ROOTS") {
        for p in std::env::split_paths(&extra) {
            if !p.as_os_str().is_empty() {
                walk_unique_model_root(&p, 3, "local", &mut scanned_dirs, &mut found);
            }
        }
    }

    let mut out: Vec<ModelEntry> = found.into_values().collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DetectedDraftModel {
    pub id: String,
    pub name: String,
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arch_hint: Option<String>,
    pub source: String,
}

fn infer_draft_arch_bucket(entry: &ModelEntry) -> Option<&'static str> {
    if let Some(ref hint) = entry.arch_hint {
        match hint.as_str() {
            "qwen4" => return Some("qwen4"),
            "qwen38" => return Some("qwen38"),
            "muse_glimmer" => return Some("muse_glimmer"),
            _ => {}
        }
    }
    let hay = format!(
        "{} {} {} {}",
        entry.name,
        entry.path,
        entry.model_type.as_deref().unwrap_or(""),
        entry.architectures.join(" ")
    )
    .to_ascii_lowercase();
    if hay.contains("muse") || hay.contains("glimmer") || hay.contains("gemma4") {
        Some("muse_glimmer")
    } else if hay.contains("qwen4")
        || hay.contains("qwen3_5_moe")
        || hay.contains("35b-a3b")
        || hay.contains("35b_a3b")
    {
        Some("qwen4")
    } else if hay.contains("qwen3.8")
        || hay.contains("qwen3_8")
        || hay.contains("qwen38")
        || hay.contains("qwen3.5")
        || hay.contains("qwen3_5")
        || hay.contains("qwen35")
        || hay.contains("27b")
    {
        Some("qwen38")
    } else {
        None
    }
}

fn is_dflash_draft_candidate(entry: &ModelEntry) -> bool {
    let hay = format!(
        "{} {} {} {}",
        entry.name,
        entry.path,
        entry.model_type.as_deref().unwrap_or(""),
        entry.architectures.join(" ")
    )
    .to_ascii_lowercase();
    if hay.contains("dspark") {
        return false;
    }
    entry.role == "draft" || hay.contains("dflash")
}

/// Discover local DFlash2 draft models grouped by canonical target architecture
/// (`qwen4`, `qwen38`, `muse_glimmer`). Uses `scan_local_models` plus existing
/// same-arch profile `draft_model` hints that actually exist on disk with `config.json`.
pub fn discover_matching_draft_models(
    db: &Db,
    cfg: &ConsoleConfig,
) -> BTreeMap<String, Vec<DetectedDraftModel>> {
    let mut by_arch: BTreeMap<String, Vec<DetectedDraftModel>> = BTreeMap::new();
    for arch in ["qwen4", "qwen38", "muse_glimmer"] {
        by_arch.insert(arch.to_string(), Vec::new());
    }
    let mut seen_by_arch: HashMap<String, HashSet<PathBuf>> = HashMap::new();

    if let Ok(models) = scan_local_models(db, cfg) {
        for entry in models {
            if !is_dflash_draft_candidate(&entry) {
                continue;
            }
            let Some(arch) = infer_draft_arch_bucket(&entry) else {
                continue;
            };
            let path_buf = PathBuf::from(&entry.path);
            let canon = fs::canonicalize(&path_buf).unwrap_or(path_buf);
            if !canon.join("config.json").is_file() {
                continue;
            }
            let set = seen_by_arch.entry(arch.to_string()).or_default();
            if set.insert(canon) {
                by_arch
                    .entry(arch.to_string())
                    .or_default()
                    .push(DetectedDraftModel {
                        id: entry.id,
                        name: entry.name,
                        path: entry.path,
                        arch_hint: entry.arch_hint,
                        source: entry.source,
                    });
            }
        }
    }

    // Supplement with any verified profile `draft_model` whose directory name did not carry arch hint.
    if let Ok(profiles) = db.list_profiles() {
        for p in profiles {
            let dm = p.rt_config.draft_model.trim();
            if dm.is_empty() {
                continue;
            }
            let arch = match p.rt_config.arch.as_str() {
                "qwen4" | "qwen38" | "muse_glimmer" => p.rt_config.arch.clone(),
                _ => continue,
            };
            let raw_path = Path::new(dm);
            let Ok(canon) = fs::canonicalize(raw_path) else {
                continue;
            };
            if !canon.is_dir() || !canon.join("config.json").is_file() {
                continue;
            }
            let set = seen_by_arch.entry(arch.clone()).or_default();
            if set.insert(canon.clone()) {
                let name = canon
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("draft")
                    .to_string();
                let id = sha256_hex(canon.to_string_lossy().as_bytes())[..16].to_string();
                by_arch.entry(arch.clone()).or_default().push(DetectedDraftModel {
                    id,
                    name,
                    path: dm.to_string(),
                    arch_hint: Some(arch),
                    source: "profile".to_string(),
                });
            }
        }
    }

    for list in by_arch.values_mut() {
        list.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.path.cmp(&b.path)));
    }
    by_arch
}

pub fn register_local_model(db: &Db, dir: &str, name: Option<&str>) -> AppResult<ModelEntry> {
    let trimmed_dir = dir.trim();
    if trimmed_dir.is_empty() || trimmed_dir.contains('\0') {
        return Err(AppError::BadRequest("请提供有效的模型目录路径".to_string()));
    }
    let real = fs::canonicalize(trimmed_dir)
        .map_err(|_| AppError::BadRequest("模型目录不存在".to_string()))?;
    let cfg_path = real.join("config.json");
    if !real.is_dir() || !cfg_path.is_file() {
        return Err(AppError::BadRequest(
            "模型目录必须包含 config.json".to_string(),
        ));
    }
    let raw = fs::read_to_string(&cfg_path)
        .map_err(|e| AppError::BadRequest(format!("读取 config.json 失败: {e}")))?;
    let _cfg_json: Value = serde_json::from_str(&raw)
        .map_err(|e| AppError::BadRequest(format!("config.json 解析失败: {e}")))?;

    let entry = inspect_model_dir(&real, &real, name, "main", "registered")
        .ok_or_else(|| AppError::BadRequest("无法读取模型元数据".to_string()))?;

    db.set_kv(
        &format!("model:{}", entry.id),
        &json!({
            "id": entry.id,
            "name": entry.name,
            "path": entry.path,
            "format": entry.format,
            "archHint": entry.arch_hint,
            "role": entry.role,
            "registered": now_ms(),
        }),
    )?;
    Ok(entry)
}

/// Safe local model removal with strict path-containment checks inside allowed model roots,
/// active model/draft protection, and active download protection.
pub fn delete_local_model(
    db: &Db,
    cfg: &ConsoleConfig,
    id: &str,
    delete_files: bool,
    active_paths: &[String],
    confirmed_path: Option<&str>,
) -> AppResult<Value> {
    let models = scan_local_models(db, cfg)?;
    let model = models
        .into_iter()
        .find(|m| m.id == id)
        .ok_or_else(|| AppError::NotFound("模型不存在".to_string()))?;

    if let Some(expected_path) = confirmed_path.filter(|s| !s.trim().is_empty()) {
        if expected_path != model.path {
            return Err(AppError::Conflict(
                "模型路径已变化，请刷新列表后重试".to_string(),
            ));
        }
    }

    let mut removed_files = false;
    if delete_files {
        let target = fs::canonicalize(&model.path)
            .map_err(|_| AppError::NotFound("模型目录不存在".to_string()))?;
        if !target.is_dir() || !target.join("config.json").is_file() {
            return Err(AppError::forbidden(
                "protected_path",
                "拒绝删除不包含 config.json 的非模型目录",
            ));
        }

        // 1. Refuse deleting any currently active main or draft model
        for active in active_paths {
            let trimmed = active.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(active_real) = fs::canonicalize(trimmed) {
                if target == active_real
                    || active_real.starts_with(&target)
                    || target.starts_with(&active_real)
                {
                    return Err(AppError::Conflict(
                        "无法删除当前正在运行的模型或草稿模型目录".to_string(),
                    ));
                }
            }
        }

        // 2. Refuse deleting any directory currently being written by an active download job (uncapped)
        if let Ok(jobs) = db.list_active_jobs_by_kind("download") {
            for job in jobs {
                if let Some(dest) = job.payload.get("destination").and_then(Value::as_str) {
                    if let Ok(dest_real) = fs::canonicalize(dest) {
                        if target == dest_real
                            || dest_real.starts_with(&target)
                            || target.starts_with(&dest_real)
                        {
                            return Err(AppError::Conflict(
                                "该模型目录正在下载中，请等待或取消下载后再删除".to_string(),
                            ));
                        }
                    }
                }
            }
        }

        // 3. Strict containment check inside allowed model roots
        let settings = db.get_settings(&cfg.root_dir)?;
        let allowed_roots = collect_allowed_model_roots(&settings);
        if allowed_roots.is_empty() {
            return Err(AppError::forbidden(
                "protected_path",
                "无法验证允许的模型根目录，拒绝删除磁盘文件",
            ));
        }
        let strictly_contained = allowed_roots
            .iter()
            .any(|root| target.starts_with(root) && target != *root);
        if !strictly_contained {
            return Err(AppError::forbidden(
                "protected_path",
                "仅允许删除模型根目录内的模型子目录，禁止删除外部路径",
            ));
        }

        // 4. Refuse deleting or enclosing any protected system/console/cache root or allowed-root parent
        let mut protected: Vec<PathBuf> = vec![
            PathBuf::from("/"),
            cfg.root_dir.clone(),
            PathBuf::from(&settings.model_root),
            PathBuf::from(&settings.cache_root),
            cfg.dsh_root.clone(),
            cfg.web_dist_dir.clone(),
            PathBuf::from("/root/.cache"),
            PathBuf::from("/root/.cache/modelscope"),
            PathBuf::from("/root/.cache/modelscope/hub"),
            PathBuf::from("/root/.cache/modelscope/hub/models"),
            PathBuf::from("/root/.cache/huggingface"),
            PathBuf::from("/root/.cache/huggingface/hub"),
            PathBuf::from("/root/.cache/huggingface/models"),
        ];
        if let Some(home) = env_non_empty("HOME") {
            let h = PathBuf::from(home);
            protected.push(h.join(".cache"));
            protected.push(h.join(".cache/modelscope"));
            protected.push(h.join(".cache/modelscope/hub"));
            protected.push(h.join(".cache/modelscope/hub/models"));
            protected.push(h.join(".cache/huggingface"));
            protected.push(h.join(".cache/huggingface/hub"));
            protected.push(h.join(".cache/huggingface/models"));
        }
        for root in &allowed_roots {
            protected.push(root.clone());
            if let Some(par) = root.parent() {
                protected.push(par.to_path_buf());
            }
        }
        for p in protected {
            if let Ok(pr) = fs::canonicalize(&p) {
                if target == pr || pr.starts_with(&target) {
                    return Err(AppError::forbidden(
                        "protected_path",
                        "禁止删除受保护的系统或控制台根目录",
                    ));
                }
            }
        }
        if target.parent().is_none() {
            return Err(AppError::forbidden(
                "protected_path",
                "禁止删除文件系统根目录",
            ));
        }

        // 5. Refuse deleting any directory containing immediate model subdirectories (`config.json`),
        //    protecting `<owner>` parent directories even if a stray `config.json` exists there.
        if let Ok(entries) = fs::read_dir(&target) {
            for ent in entries.flatten() {
                let child = ent.path();
                if child.is_dir() && child.join("config.json").is_file() {
                    return Err(AppError::forbidden(
                        "protected_path",
                        "禁止删除包含其他子模型目录的父级文件夹",
                    ));
                }
            }
        }

        fs::remove_dir_all(&target)
            .map_err(|e| AppError::Internal(format!("删除模型文件失败: {e}")))?;
        removed_files = true;
    }

    let _ = db.delete_kv(&format!("model:{id}"));
    let _ = db.delete_kv(&format!("legacy:model:{id}"));

    Ok(json!({
        "ok": true,
        "deleted": true,
        "id": id,
        "path": model.path,
        "removedFiles": removed_files,
    }))
}

/// Backward-compatible wrapper around `delete_local_model`.
pub fn delete_model(
    db: &Db,
    cfg: &ConsoleConfig,
    id: &str,
    delete_files: bool,
    active_model_path: Option<&str>,
) -> AppResult<Value> {
    let active: Vec<String> = active_model_path
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| vec![s.to_string()])
        .unwrap_or_default();
    delete_local_model(db, cfg, id, delete_files, &active, None)
}

fn collect_allowed_model_roots(settings: &ConsoleSettings) -> Vec<PathBuf> {
    let resolved = resolve_model_roots(settings, None);
    let hf_hub_env = env_non_empty("HF_HUB_CACHE");
    let hf_home_env = env_non_empty("HF_HOME");
    let home_env = env_non_empty("HOME");

    let mut roots = Vec::new();
    let mut push_if_valid = |p: &Path| {
        if let Ok(canon) = fs::canonicalize(p) {
            // Never treat a filesystem root (e.g. `/` or `C:\`) as an allowed deletion root.
            if canon.is_dir() && canon.parent().is_some() && !roots.contains(&canon) {
                roots.push(canon);
            }
        }
    };
    if !settings.model_root.trim().is_empty() {
        push_if_valid(Path::new(&settings.model_root));
    }
    push_if_valid(Path::new(&resolved.modelscope_models_dir));
    push_if_valid(Path::new(&resolved.huggingface_models_dir));
    push_if_valid(Path::new("/root/.cache/modelscope/hub/models"));
    push_if_valid(Path::new("/root/.cache/modelscope/hub"));
    for hub in collect_hf_hub_cache_dirs_with(
        hf_hub_env.as_deref(),
        hf_home_env.as_deref(),
        home_env.as_deref(),
    ) {
        push_if_valid(&hub);
    }
    if let Ok(extra) = std::env::var("SM75_EXTRA_MODEL_ROOTS") {
        for p in std::env::split_paths(&extra) {
            if !p.as_os_str().is_empty() {
                push_if_valid(&p);
            }
        }
    }
    roots
}

/// Paginated search across HuggingFace Hub and ModelScope returning
/// `{ provider, items, page, pageSize, hasMore, more, total }`.
pub async fn search_remote_models_paged(
    http: &reqwest::Client,
    provider: &str,
    query: &str,
    page: usize,
    page_size: usize,
) -> AppResult<Value> {
    let q = query.trim();
    if q.is_empty() || q.len() > 160 {
        return Err(AppError::BadRequest(
            "请输入模型关键词（1–160 字符）".to_string(),
        ));
    }
    let page = page.clamp(1, MAX_SEARCH_PAGE);
    let page_size = page_size.clamp(1, MAX_SEARCH_PAGE_SIZE);

    match provider {
        "huggingface" => {
            let limit = page.saturating_mul(page_size).saturating_add(1).min(501);
            let resp = http
                .get("https://huggingface.co/api/models")
                .query(&[
                    ("search", q),
                    ("sort", "downloads"),
                    ("direction", "-1"),
                    ("limit", &limit.to_string()),
                ])
                .timeout(Duration::from_secs(20))
                .send()
                .await
                .map_err(|e| AppError::BadGateway(format!("Hugging Face 搜索请求失败: {e}")))?;
            if !resp.status().is_success() {
                return Err(AppError::BadGateway(format!(
                    "Hugging Face 搜索失败: HTTP {}",
                    resp.status()
                )));
            }
            let data: Vec<Value> = resp
                .json()
                .await
                .map_err(|e| AppError::BadGateway(format!("解析 Hugging Face 结果失败: {e}")))?;
            Ok(parse_hf_search_page(data, page, page_size))
        }
        "modelscope" => {
            let resp = http
                .put("https://www.modelscope.cn/api/v1/dolphin/models")
                .json(&json!({
                    "PageNumber": page,
                    "PageSize": page_size,
                    "Name": q,
                    "SortBy": "Default",
                    "Target": "",
                    "Criterion": [],
                    "SingleCriterion": [],
                }))
                .timeout(Duration::from_secs(20))
                .send()
                .await
                .map_err(|e| AppError::BadGateway(format!("ModelScope 搜索请求失败: {e}")))?;
            if !resp.status().is_success() {
                return Err(AppError::BadGateway(format!(
                    "ModelScope 搜索失败: HTTP {}",
                    resp.status()
                )));
            }
            let body: Value = resp
                .json()
                .await
                .map_err(|e| AppError::BadGateway(format!("解析 ModelScope 结果失败: {e}")))?;
            parse_modelscope_search_page(&body, page, page_size)
        }
        _ => Err(AppError::BadRequest(
            "下载源仅支持 huggingface 或 modelscope".to_string(),
        )),
    }
}

/// Backward-compatible 4-arg remote model search (defaults to `page_size = 12`).
pub async fn search_remote_models(
    http: &reqwest::Client,
    provider: &str,
    query: &str,
    page: u32,
) -> AppResult<Value> {
    search_remote_models_paged(http, provider, query, page as usize, DEFAULT_SEARCH_PAGE_SIZE).await
}

pub fn parse_hf_search_page(data: Vec<Value>, page: usize, page_size: usize) -> Value {
    let page = page.max(1);
    let page_size = page_size.clamp(1, MAX_SEARCH_PAGE_SIZE);
    let start = (page - 1).saturating_mul(page_size);
    let end = page.saturating_mul(page_size);
    let has_more = data.len() > end;
    let total: Option<u64> = if !has_more {
        Some(data.len() as u64)
    } else {
        None
    };
    let items: Vec<Value> = data
        .into_iter()
        .skip(start)
        .take(page_size)
        .map(|m| {
            let id = m.get("id").and_then(Value::as_str).unwrap_or("");
            json!({
                "id": id,
                "name": id,
                "downloads": m.get("downloads"),
                "likes": m.get("likes"),
                "task": m.get("pipeline_tag").and_then(Value::as_str).unwrap_or(""),
                "tags": m.get("tags").cloned().unwrap_or_else(|| json!([])),
                "lastModified": m.get("lastModified"),
            })
        })
        .collect();
    json!({
        "provider": "huggingface",
        "items": items,
        "page": page,
        "pageSize": page_size,
        "hasMore": has_more,
        "more": has_more,
        "total": total,
    })
}

pub fn parse_modelscope_search_page(
    body: &Value,
    page: usize,
    page_size: usize,
) -> AppResult<Value> {
    let page = page.max(1);
    let page_size = page_size.clamp(1, MAX_SEARCH_PAGE_SIZE);
    if let Some(code) = body.get("Code").and_then(Value::as_i64) {
        if code != 200 {
            let msg = body
                .get("Message")
                .and_then(Value::as_str)
                .unwrap_or("ModelScope 返回非 200 状态码");
            return Err(AppError::BadGateway(format!(
                "ModelScope 搜索失败 (Code={code}): {msg}"
            )));
        }
    }
    let model_obj = body.get("Data").and_then(|d| d.get("Model"));
    let total = model_obj
        .and_then(|m| m.get("TotalCount"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let models = model_obj
        .and_then(|m| m.get("Models"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let items: Vec<Value> = models
        .into_iter()
        .map(|m| {
            let p = m.get("Path").and_then(Value::as_str).unwrap_or("");
            let n = m.get("Name").and_then(Value::as_str).unwrap_or("");
            let cn = m
                .get("ChineseName")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(n);
            let task = m
                .get("Tasks")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join(" / ")
                })
                .unwrap_or_default();
            json!({
                "id": format!("{p}/{n}"),
                "name": cn,
                "downloads": m.get("Downloads"),
                "likes": m.get("Stars"),
                "task": task,
                "tags": m.get("Libraries").cloned().unwrap_or_else(|| json!([])),
            })
        })
        .collect();
    let has_more = ((page as u64).saturating_mul(page_size as u64)) < total;
    Ok(json!({
        "provider": "modelscope",
        "items": items,
        "page": page,
        "pageSize": page_size,
        "hasMore": has_more,
        "more": has_more,
        "total": total,
    }))
}

#[derive(Default)]
pub struct DownloadJobRegistry {
    handles: parking_lot::Mutex<HashMap<String, tokio::sync::oneshot::Sender<()>>>,
}

impl DownloadJobRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&self, job_id: String, cancel_tx: tokio::sync::oneshot::Sender<()>) {
        self.handles.lock().insert(job_id, cancel_tx);
    }

    pub fn remove(&self, job_id: &str) {
        self.handles.lock().remove(job_id);
    }

    /// Signal an active download job to terminate its subprocess group.
    pub fn cancel(&self, job_id: &str) -> bool {
        if let Some(tx) = self.handles.lock().remove(job_id) {
            let _ = tx.send(());
            true
        } else {
            false
        }
    }

    /// Terminate all active download subprocesses (e.g. during console shutdown).
    pub fn cancel_all(&self) {
        let mut map = self.handles.lock();
        for (_, tx) in map.drain() {
            let _ = tx.send(());
        }
    }
}

fn is_valid_repo_id(repo: &str) -> bool {
    repo.split_once('/')
        .map(|(a, b)| {
            !a.is_empty()
                && !b.is_empty()
                && !b.contains('/')
                && a != "."
                && b != "."
                && a != ".."
                && b != ".."
                && !a.starts_with('.')
                && !b.starts_with('.')
                && !repo.contains("..")
                && repo
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'-' | b'_' | b'/'))
        })
        .unwrap_or(false)
}

fn derive_modelscope_cache_root(ms_models_dir: &Path) -> PathBuf {
    let mut cur = ms_models_dir;
    if cur.file_name() == Some(OsStr::new("models")) {
        if let Some(parent) = cur.parent() {
            if !parent.as_os_str().is_empty() {
                cur = parent;
            }
        }
    }
    if cur.file_name() == Some(OsStr::new("hub")) {
        if let Some(parent) = cur.parent() {
            if !parent.as_os_str().is_empty() {
                cur = parent;
            }
        }
    }
    cur.to_path_buf()
}

async fn terminate_download_child(child: &mut tokio::process::Child) {
    if let Ok(Some(_)) = child.try_wait() {
        return;
    }
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        unsafe {
            libc::kill(-(pid as libc::pid_t), libc::SIGTERM);
        }
    }
    #[cfg(not(unix))]
    {
        let _ = child.start_kill();
    }
    if tokio::time::timeout(Duration::from_secs(5), child.wait())
        .await
        .is_err()
    {
        #[cfg(unix)]
        if let Some(pid) = child.id() {
            unsafe {
                libc::kill(-(pid as libc::pid_t), libc::SIGKILL);
            }
        }
        let _ = child.kill().await;
        let _ = child.wait().await;
    }
}

pub fn spawn_model_download_job(
    db: Arc<Db>,
    sse: Arc<SseHub>,
    cfg: &ConsoleConfig,
    repo: &str,
    provider: &str,
) -> AppResult<Value> {
    spawn_model_download_job_with_registry(db, sse, cfg, repo, provider, None)
}

pub fn spawn_model_download_job_with_registry(
    db: Arc<Db>,
    sse: Arc<SseHub>,
    cfg: &ConsoleConfig,
    repo: &str,
    provider: &str,
    registry: Option<Arc<DownloadJobRegistry>>,
) -> AppResult<Value> {
    let repo = repo.trim();
    if !is_valid_repo_id(repo) {
        return Err(AppError::BadRequest("模型 ID 格式应为 owner/name".to_string()));
    }
    if provider != "huggingface" && provider != "modelscope" {
        return Err(AppError::BadRequest(
            "下载源仅支持 huggingface 或 modelscope".to_string(),
        ));
    }

    let (owner, repo_name) = repo
        .split_once('/')
        .ok_or_else(|| AppError::BadRequest("模型 ID 格式应为 owner/name".to_string()))?;

    let settings = db.get_settings(&cfg.root_dir)?;
    let roots = resolve_model_roots(&settings, None);
    let ms_models_dir = PathBuf::from(&roots.modelscope_models_dir);
    let hf_models_dir = PathBuf::from(&roots.huggingface_models_dir);

    let destination = if provider == "modelscope" {
        ms_models_dir.join(owner).join(repo_name)
    } else {
        hf_models_dir.join(owner).join(repo_name)
    };
    fs::create_dir_all(&destination)
        .map_err(|e| AppError::Internal(format!("创建模型下载目录失败: {e}")))?;

    let payload = json!({
        "repo": repo,
        "provider": provider,
        "destination": destination.to_string_lossy(),
    });
    let job = db.create_job("download", &payload)?;
    let job_id = job.id.clone();

    let (cancel_tx, mut cancel_rx) = tokio::sync::oneshot::channel::<()>();
    if let Some(ref reg) = registry {
        reg.register(job_id.clone(), cancel_tx);
    } else {
        drop(cancel_tx);
    }

    let py_code = if provider == "modelscope" {
        "import sys; from modelscope import snapshot_download; snapshot_download(model_id=sys.argv[1], local_dir=sys.argv[2])"
    } else {
        "import inspect, sys; from huggingface_hub import snapshot_download; kw = {'repo_id': sys.argv[1], 'local_dir': sys.argv[2]}; (kw.__setitem__('local_dir_use_symlinks', False) if 'local_dir_use_symlinks' in inspect.signature(snapshot_download).parameters else None); snapshot_download(**kw)"
    };

    let ms_cache_root = derive_modelscope_cache_root(&ms_models_dir);
    let hf_home_root = if hf_models_dir.file_name() == Some(OsStr::new("models")) {
        hf_models_dir
            .parent()
            .unwrap_or(&hf_models_dir)
            .to_path_buf()
    } else {
        hf_models_dir.clone()
    };
    let hf_hub_cache_root = hf_home_root.join("hub");

    let tools_python = cfg.tools_python.clone();
    let repo_owned = repo.to_string();
    let dest_owned = destination.to_string_lossy().to_string();
    let dest_return = dest_owned.clone();
    let job_id_bg = job_id.clone();
    let has_registry = registry.is_some();

    sse.emit_job_update(json!({
        "id": job_id,
        "kind": "download",
        "state": "running",
        "repo": repo,
        "provider": provider,
        "destination": dest_return,
        "updatedAt": now_ms(),
    }));

    tokio::spawn(async move {
        let mut cancelled = (has_registry && cancel_rx.try_recv().is_ok())
            || db.is_job_cancelled(&job_id_bg);

        let mut cmd = Command::new(&tools_python);
        cmd.args(["-c", py_code, &repo_owned, &dest_owned])
            .env("HF_HOME", &hf_home_root)
            .env("HF_HUB_CACHE", &hf_hub_cache_root)
            .env("MODELSCOPE_CACHE", &ms_cache_root)
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        cmd.process_group(0);

        let mut log = String::new();
        let (state, exit_code) = if cancelled {
            ("cancelled", Some(-1))
        } else {
            match cmd.spawn() {
                Ok(mut child) => {
                    let log_shared = Arc::new(parking_lot::Mutex::new(String::new()));
                    let out_task = child.stdout.take().map(|out| {
                        let ls = Arc::clone(&log_shared);
                        tokio::spawn(async move {
                            let mut reader = BufReader::new(out);
                            let mut line = String::new();
                            while let Ok(n) = reader.read_line(&mut line).await {
                                if n == 0 {
                                    break;
                                }
                                let mut g = ls.lock();
                                g.push_str(&line);
                                crate::config::truncate_utf8_tail_in_place(&mut g, 64_000);
                                line.clear();
                            }
                        })
                    });
                    let err_task = child.stderr.take().map(|stderr| {
                        let ls = Arc::clone(&log_shared);
                        tokio::spawn(async move {
                            let mut reader = BufReader::new(stderr);
                            let mut line = String::new();
                            while let Ok(n) = reader.read_line(&mut line).await {
                                if n == 0 {
                                    break;
                                }
                                let mut g = ls.lock();
                                g.push_str(&line);
                                crate::config::truncate_utf8_tail_in_place(&mut g, 64_000);
                                line.clear();
                            }
                        })
                    });

                    let wait_res = if has_registry {
                        tokio::select! {
                            res = child.wait() => Some(res),
                            recv = &mut cancel_rx => {
                                if recv.is_ok() || db.is_job_cancelled(&job_id_bg) {
                                    cancelled = true;
                                    terminate_download_child(&mut child).await;
                                    None
                                } else {
                                    Some(child.wait().await)
                                }
                            }
                        }
                    } else {
                        Some(child.wait().await)
                    };

                    if let Some(t) = out_task {
                        let _ = t.await;
                    }
                    if let Some(t) = err_task {
                        let _ = t.await;
                    }
                    log = log_shared.lock().clone();

                    if cancelled || db.is_job_cancelled(&job_id_bg) {
                        cancelled = true;
                        ("cancelled", Some(-1))
                    } else {
                        match wait_res {
                            Some(Ok(st)) if st.success() => {
                                if !db.is_job_cancelled(&job_id_bg) {
                                    let _ = register_local_model(&db, &dest_owned, Some(&repo_owned));
                                    ("complete", st.code())
                                } else {
                                    cancelled = true;
                                    ("cancelled", Some(-1))
                                }
                            }
                            Some(Ok(st)) => ("failed", st.code()),
                            Some(Err(e)) => {
                                log.push_str(&format!("\nwait error: {e}"));
                                ("failed", None)
                            }
                            None => ("cancelled", Some(-1)),
                        }
                    }
                }
                Err(e) => {
                    log.push_str(&format!("spawn error: {e}"));
                    ("failed", None)
                }
            }
        };

        if let Some(ref reg) = registry {
            reg.remove(&job_id_bg);
        }

        // Never overwrite a cancelled job in DB with "complete" or "failed"
        if cancelled || db.is_job_cancelled(&job_id_bg) {
            if !db.is_job_cancelled(&job_id_bg) {
                let fin = now_ms();
                let _ = db.update_job(&job_id_bg, "cancelled", &log, Some(-1), Some(fin));
                sse.emit_job_update(json!({
                    "id": job_id_bg,
                    "kind": "download",
                    "state": "cancelled",
                    "exitCode": -1,
                    "logTail": log.chars().rev().take(1000).collect::<String>().chars().rev().collect::<String>(),
                    "updatedAt": fin,
                }));
            }
            return;
        }

        let fin = now_ms();
        let _ = db.update_job(&job_id_bg, state, &log, exit_code, Some(fin));
        sse.emit_job_update(json!({
            "id": job_id_bg,
            "kind": "download",
            "state": state,
            "exitCode": exit_code,
            "logTail": log.chars().rev().take(1000).collect::<String>().chars().rev().collect::<String>(),
            "updatedAt": fin,
        }));
    });

    Ok(json!({
        "id": job_id,
        "state": "running",
        "repo": repo,
        "provider": provider,
        "destination": dest_return,
    }))
}

fn detect_model_format(cfg: &Value, dir: &Path) -> String {
    let qm = cfg
        .get("quantization_config")
        .and_then(|q| q.get("quant_method"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let dir_name = dir.to_string_lossy().to_ascii_lowercase();
    if qm.contains("fp4")
        || qm.contains("nvfp4")
        || qm.contains("modelopt")
        || dir_name.contains("nvfp4")
    {
        return "nvfp4".to_string();
    }
    if qm.contains("fp8") || dir_name.contains("fp8") {
        return "fp8".to_string();
    }
    "fp16".to_string()
}

fn detect_arch_hint(cfg: &Value, dir: &Path, architectures: &[String]) -> Option<String> {
    let model_type = cfg
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let arch_joined = architectures.join(" ").to_ascii_lowercase();
    let dir_name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let combined = format!("{model_type} {arch_joined} {dir_name}");

    if combined.contains("muse") || combined.contains("glimmer") || combined.contains("gemma4") {
        return Some("muse_glimmer".to_string());
    }
    if combined.contains("qwen4")
        || combined.contains("qwen3_5_moe")
        || combined.contains("qwen3_next")
        || (combined.contains("qwen") && combined.contains("35b-a3b"))
    {
        return Some("qwen4".to_string());
    }
    if combined.contains("qwen3_8")
        || combined.contains("qwen3.8")
        || combined.contains("qwen38")
        || combined.contains("qwen3_5")
        || combined.contains("qwen3.5")
        || combined.contains("qwen35")
    {
        return Some("qwen38".to_string());
    }
    if combined.contains("qwen3") {
        return Some("qwen3".to_string());
    }
    if combined.contains("qwen2") {
        return Some("qwen2".to_string());
    }
    if combined.contains("deepseek") {
        return Some("deepseek".to_string());
    }
    if combined.contains("llama") {
        return Some("llama".to_string());
    }
    if !model_type.is_empty() {
        return Some(model_type);
    }
    architectures.first().cloned()
}

fn detect_has_vision(cfg: &Value, architectures: &[String]) -> bool {
    if cfg.get("vision_config").is_some() || cfg.get("visual").is_some() {
        return true;
    }
    architectures.iter().any(|a| {
        let low = a.to_ascii_lowercase();
        low.contains("vl") || low.contains("vision") || low.contains("multimodal")
    })
}

fn detect_context_length(cfg: &Value) -> Option<u64> {
    cfg.get("max_position_embeddings")
        .and_then(Value::as_u64)
        .or_else(|| {
            cfg.get("text_config")
                .and_then(|tc| tc.get("max_position_embeddings"))
                .and_then(Value::as_u64)
        })
        .or_else(|| {
            cfg.get("llm_config")
                .and_then(|lc| lc.get("max_position_embeddings"))
                .and_then(Value::as_u64)
        })
        .or_else(|| cfg.get("max_seq_len").and_then(Value::as_u64))
        .or_else(|| cfg.get("n_positions").and_then(Value::as_u64))
}

fn is_draft_config(cfg: &Value) -> bool {
    if cfg.get("dflash_config").is_some()
        || cfg
            .get("model_type")
            .and_then(Value::as_str)
            .map(|s| {
                let l = s.to_ascii_lowercase();
                l.contains("dflash") || l.contains("dspark") || l.contains("draft")
            })
            .unwrap_or(false)
    {
        return true;
    }
    cfg.get("architectures")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .any(|a| a.contains("DFlash") || a.contains("Draft") || a.contains("DSpark"))
        })
        .unwrap_or(false)
}

fn measure_model_disk_usage(dir: &Path) -> (Option<u64>, Option<u64>, Option<f64>, Option<f64>) {
    let mut total_bytes = 0u64;
    let mut weight_bytes = 0u64;
    fn walk(d: &Path, depth: u8, total_bytes: &mut u64, weight_bytes: &mut u64) {
        if depth > 5 {
            return;
        }
        let Ok(entries) = fs::read_dir(d) else {
            return;
        };
        for ent in entries.flatten() {
            let p = ent.path();
            let name = ent.file_name().to_string_lossy().to_ascii_lowercase();
            if name == ".git" {
                continue;
            }
            let Ok(meta) = fs::symlink_metadata(&p) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                // Follow regular-file symlinks (e.g. HF hub snapshot blobs) while never following dir symlinks.
                if let Ok(target_meta) = fs::metadata(&p) {
                    if target_meta.is_file() {
                        let sz = target_meta.len();
                        *total_bytes = total_bytes.saturating_add(sz);
                        if name.ends_with(".safetensors")
                            || name.ends_with(".bin")
                            || name.ends_with(".pt")
                            || name.ends_with(".pth")
                            || name.ends_with(".gguf")
                            || name.ends_with(".onnx")
                        {
                            *weight_bytes = weight_bytes.saturating_add(sz);
                        }
                    }
                }
                continue;
            }
            if meta.is_dir() {
                walk(&p, depth + 1, total_bytes, weight_bytes);
            } else if meta.is_file() {
                let sz = meta.len();
                *total_bytes = total_bytes.saturating_add(sz);
                if name.ends_with(".safetensors")
                    || name.ends_with(".bin")
                    || name.ends_with(".pt")
                    || name.ends_with(".pth")
                    || name.ends_with(".gguf")
                    || name.ends_with(".onnx")
                {
                    *weight_bytes = weight_bytes.saturating_add(sz);
                }
            }
        }
    }
    walk(dir, 0, &mut total_bytes, &mut weight_bytes);
    let to_gib = |b: u64| {
        if b == 0 {
            None
        } else {
            Some(((b as f64) / (1024.0 * 1024.0 * 1024.0) * 10.0).round() / 10.0)
        }
    };
    (
        if total_bytes > 0 { Some(total_bytes) } else { None },
        if weight_bytes > 0 { Some(weight_bytes) } else { None },
        to_gib(total_bytes),
        to_gib(weight_bytes),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    fn make_fake_model(dir: &Path, cfg_json: Value, weight_len: usize) {
        fs::create_dir_all(dir).unwrap();
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&cfg_json).unwrap(),
        )
        .unwrap();
        fs::write(dir.join("model.safetensors"), vec![0u8; weight_len]).unwrap();
    }

    #[test]
    fn test_scan_register_arch_hints_and_safe_delete_containment() {
        let tmp = std::env::temp_dir().join(format!("sm75-models-test-{}", Uuid::new_v4()));
        let model_root = tmp.join("models");
        let outside_root = tmp.join("outside");
        fs::create_dir_all(&model_root).unwrap();
        fs::create_dir_all(&outside_root).unwrap();

        let cfg = ConsoleConfig {
            root_dir: tmp.clone(),
            ..ConsoleConfig::default()
        };
        let db = Db::open(&tmp).unwrap();
        let mut settings = db.get_settings(&tmp).unwrap();
        settings.model_root = model_root.to_string_lossy().to_string();
        db.save_settings(&settings).unwrap();

        // 1. Model inside model_root
        let inside_dir = model_root.join("Qwen4-35B-A3B-NVFP4");
        make_fake_model(
            &inside_dir,
            json!({
                "model_type": "qwen3_5_moe",
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "quantization_config": { "quant_method": "modelopt_fp4" },
                "vision_config": { "hidden_size": 1152 },
                "text_config": { "max_position_embeddings": 262144 }
            }),
            4096,
        );

        // 2. Model outside model_root (registered explicitly)
        let outside_dir = outside_root.join("External-Muse-Glimmer");
        make_fake_model(
            &outside_dir,
            json!({
                "model_type": "muse_glimmer",
                "architectures": ["MuseGlimmerForConditionalGeneration"],
                "max_position_embeddings": 131072
            }),
            2048,
        );
        let reg = register_local_model(&db, &outside_dir.to_string_lossy(), Some("External Muse"))
            .unwrap();
        assert_eq!(reg.arch_hint.as_deref(), Some("muse_glimmer"));
        assert_eq!(reg.context, Some(131072));
        assert!(reg.size_bytes.unwrap_or(0) >= 2048);

        let listed = scan_local_models(&db, &cfg).unwrap();
        assert_eq!(listed.len(), 2);
        let qwen_entry = listed
            .iter()
            .find(|m| m.name == "Qwen4-35B-A3B-NVFP4")
            .unwrap();
        assert_eq!(qwen_entry.arch_hint.as_deref(), Some("qwen4"));
        assert_eq!(qwen_entry.format, "nvfp4");
        assert!(qwen_entry.has_vision);
        assert_eq!(qwen_entry.context, Some(262144));
        assert_eq!(qwen_entry.weight_bytes, Some(4096));

        // 3. Refuse deleting files outside allowed model_root!
        let err_outside = delete_local_model(&db, &cfg, &reg.id, true, &[], None);
        assert!(matches!(err_outside, Err(AppError::Forbidden { .. })));
        assert!(outside_dir.exists());

        // 4. Unregistering external model (delete_files = false) works without removing files
        let unreg = delete_local_model(&db, &cfg, &reg.id, false, &[], None).unwrap();
        assert_eq!(unreg["removedFiles"], false);
        assert!(outside_dir.exists());

        // 5. Refuse deleting currently running model
        let err_active = delete_local_model(
            &db,
            &cfg,
            &qwen_entry.id,
            true,
            &[qwen_entry.path.clone()],
            None,
        );
        assert!(matches!(err_active, Err(AppError::Conflict(_))));
        assert!(inside_dir.exists());

        // 6. Refuse deleting when confirmed_path mismatches
        let err_mismatch = delete_local_model(
            &db,
            &cfg,
            &qwen_entry.id,
            true,
            &[],
            Some("/wrong/path"),
        );
        assert!(matches!(err_mismatch, Err(AppError::Conflict(_))));

        // 7. Deleting model strictly inside model_root removes directory cleanly
        let ok_del = delete_local_model(
            &db,
            &cfg,
            &qwen_entry.id,
            true,
            &[],
            Some(&qwen_entry.path),
        )
        .unwrap();
        assert_eq!(ok_del["removedFiles"], true);
        assert!(!inside_dir.exists());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_hf_and_modelscope_pagination_parsing() {
        // HF: 5 items returned when requesting page=2, page_size=2 (limit=5) -> hasMore=true
        let hf_raw: Vec<Value> = (1..=5)
            .map(|i| json!({ "id": format!("org/model-{i}"), "downloads": i * 100, "likes": i }))
            .collect();
        let hf_page2 = parse_hf_search_page(hf_raw, 2, 2);
        assert_eq!(hf_page2["page"], 2);
        assert_eq!(hf_page2["pageSize"], 2);
        assert_eq!(hf_page2["hasMore"], true);
        assert_eq!(hf_page2["more"], true);
        assert_eq!(hf_page2["items"].as_array().unwrap().len(), 2);
        assert_eq!(hf_page2["items"][0]["id"], "org/model-3");
        assert_eq!(hf_page2["items"][1]["id"], "org/model-4");

        // HF last page: 3 items for page=2, page_size=2 -> hasMore=false, total=3
        let hf_last_raw: Vec<Value> = (1..=3)
            .map(|i| json!({ "id": format!("org/m-{i}") }))
            .collect();
        let hf_last = parse_hf_search_page(hf_last_raw, 2, 2);
        assert_eq!(hf_last["hasMore"], false);
        assert_eq!(hf_last["total"], 3);
        assert_eq!(hf_last["items"].as_array().unwrap().len(), 1);

        // ModelScope pagination with TotalCount
        let ms_body = json!({
            "Code": 200,
            "Data": {
                "Model": {
                    "TotalCount": 25,
                    "Models": [
                        { "Path": "Qwen", "Name": "Qwen4-35B", "ChineseName": "千问4", "Downloads": 5000, "Stars": 120, "Tasks": ["text-generation"], "Libraries": ["transformers"] }
                    ]
                }
            }
        });
        let ms_p1 = parse_modelscope_search_page(&ms_body, 1, 10).unwrap();
        assert_eq!(ms_p1["page"], 1);
        assert_eq!(ms_p1["pageSize"], 10);
        assert_eq!(ms_p1["total"], 25);
        assert_eq!(ms_p1["hasMore"], true);
        assert_eq!(ms_p1["items"][0]["id"], "Qwen/Qwen4-35B");
        assert_eq!(ms_p1["items"][0]["task"], "text-generation");

        let ms_p3 = parse_modelscope_search_page(&ms_body, 3, 10).unwrap();
        assert_eq!(ms_p3["hasMore"], false);
    }

    #[test]
    fn test_resolve_model_roots_and_hf_hub_snapshot_scan() {
        let tmp = std::env::temp_dir().join(format!("sm75-roots-test-{}", Uuid::new_v4()));
        let mut settings = ConsoleSettings::default_for_root(&tmp);
        settings.model_root = tmp.join("models").to_string_lossy().to_string();

        // ModelScope cache env normalization
        assert_eq!(
            resolve_modelscope_models_dir_with(&settings, Some("/cache/ms"), None),
            PathBuf::from("/cache/ms/hub/models")
        );
        assert_eq!(
            resolve_modelscope_models_dir_with(&settings, Some("/cache/ms/hub"), None),
            PathBuf::from("/cache/ms/hub/models")
        );
        assert_eq!(
            resolve_modelscope_models_dir_with(&settings, Some("/cache/ms/hub/models/"), None),
            PathBuf::from("/cache/ms/hub/models")
        );

        // HF_HOME normalization
        assert_eq!(
            resolve_huggingface_models_dir_with(&settings, Some("/cache/hf"), None),
            PathBuf::from("/cache/hf/models")
        );

        // HF hub cache `models--org--repo/refs/main -> snapshots/<rev>` scan
        let hub_dir = tmp.join("hf_hub");
        let snap_rev = "0123456789abcdef";
        let snap_dir = hub_dir
            .join("models--Qwen--Qwen4-35B-A3B")
            .join("snapshots")
            .join(snap_rev);
        make_fake_model(
            &snap_dir,
            json!({ "model_type": "qwen3_5_moe", "max_position_embeddings": 262144 }),
            1024,
        );
        fs::create_dir_all(hub_dir.join("models--Qwen--Qwen4-35B-A3B").join("refs")).unwrap();
        fs::write(
            hub_dir
                .join("models--Qwen--Qwen4-35B-A3B")
                .join("refs")
                .join("main"),
            format!("{snap_rev}\n"),
        )
        .unwrap();

        let mut discovered: Vec<(String, PathBuf)> = Vec::new();
        scan_hf_hub_cache_dir(&hub_dir, &mut |dir, name, _, _| {
            discovered.push((name.unwrap_or("").to_string(), dir.to_path_buf()));
        });
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].0, "Qwen/Qwen4-35B-A3B");
        assert_eq!(discovered[0].1, snap_dir);

        // Hidden dot-dirs (`.sdk-cache`, `.sm75pack_cache`) are skipped during generic walk
        let scan_root = tmp.join("scan_root");
        make_fake_model(
            &scan_root.join(".sdk-cache").join("HiddenModel"),
            json!({ "model_type": "qwen4" }),
            512,
        );
        make_fake_model(
            &scan_root.join("Qwen").join("VisibleModel"),
            json!({ "model_type": "qwen4" }),
            512,
        );
        let mut walked = Vec::new();
        walk_model_dir(&scan_root, 0, 3, "local", &mut |dir, _, _, _| {
            walked.push(dir.file_name().unwrap().to_string_lossy().to_string());
        });
        assert_eq!(walked, vec!["VisibleModel".to_string()]);

        // P1-2: MODELSCOPE_CACHE strips BOTH trailing `models` and `hub` (never `hub/hub`)
        assert_eq!(
            derive_modelscope_cache_root(Path::new("/root/.cache/modelscope/hub/models")),
            PathBuf::from("/root/.cache/modelscope")
        );
        assert_eq!(
            derive_modelscope_cache_root(Path::new("/data/ms/hub/models")),
            PathBuf::from("/data/ms")
        );
        assert_eq!(
            derive_modelscope_cache_root(Path::new("/data/models/modelscope")),
            PathBuf::from("/data/models/modelscope")
        );

        // P1-3: repo ID validation rejects `.`, `..`, and dot-prefixed segments
        assert!(is_valid_repo_id("Qwen/Qwen4-35B-A3B"));
        assert!(is_valid_repo_id("org_1/model.v2-fp4"));
        for bad in ["./foo", "foo/.", "../foo", "foo/..", ".hidden/repo", "owner/.repo", "a/b/c", "noslash"] {
            assert!(!is_valid_repo_id(bad), "should reject repo id {bad}");
        }

        // P1-3: delete_local_model refuses deleting an `<owner>` folder containing child models
        // even if a stray `config.json` exists inside `<owner>`
        let guard_root = tmp.join("guard_models");
        let owner_dir = guard_root.join("Qwen");
        let child_model_dir = owner_dir.join("RealModel");
        make_fake_model(&owner_dir, json!({ "model_type": "qwen4" }), 128);
        make_fake_model(&child_model_dir, json!({ "model_type": "qwen4" }), 256);
        let guard_db_dir = tmp.join("guard_db");
        fs::create_dir_all(&guard_db_dir).unwrap();
        let guard_cfg = ConsoleConfig {
            root_dir: guard_db_dir.clone(),
            ..ConsoleConfig::default()
        };
        let guard_db = Db::open(&guard_db_dir).unwrap();
        let mut gsettings = guard_db.get_settings(&guard_db_dir).unwrap();
        gsettings.model_root = guard_root.to_string_lossy().to_string();
        guard_db.save_settings(&gsettings).unwrap();
        let owner_entry = register_local_model(&guard_db, &owner_dir.to_string_lossy(), Some("Qwen")).unwrap();
        let err_parent = delete_local_model(&guard_db, &guard_cfg, &owner_entry.id, true, &[], None);
        assert!(matches!(err_parent, Err(AppError::Forbidden { .. })));
        assert!(child_model_dir.exists());

        let _ = fs::remove_dir_all(&tmp);
    }
}
