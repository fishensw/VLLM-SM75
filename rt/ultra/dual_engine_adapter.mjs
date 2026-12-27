// SPDX-License-Identifier: Apache-2.0
// VLLM-SM75-RT Ultra Engine Adapter (`sm75-rt`).
// Zero external dependencies; maps Ultra scene cards and user edits directly to
// `/usr/local/bin/sm75-rt` CLI flags, readiness probes, spec-decode auth hash,
// and benchmark metadata tagger.

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";

export const ENGINE_RUNTIMES = Object.freeze(["sm75-rt"]);
export const DEFAULT_ENGINE_RUNTIME = "sm75-rt";
export const DEFAULT_SM75_RT_BIN = "/usr/local/bin/sm75-rt";
export const DENSE_QUANT_MODES = Object.freeze(["int8-group128", "w8a16", "fp16"]);
export const LM_HEAD_QUANT_MODES = Object.freeze(["w8a16", "fp16", "int8-group128"]);
export const DEFAULT_SSD_CACHE_MAX_GB = 256;
export const DEFAULT_IMAGE_EMBED_CACHE_MB = 2048;
export const PLE_RAM_MODES = Object.freeze(["auto", "ram", "disk"]);
export const PREFILL_CHUNK_MODES = Object.freeze(["auto", "12288", "5120", "locked_2048"]);
export const VISION_RESIDENCY_MODES = Object.freeze(["ephemeral", "resident", "off"]);

// Lossless-AR guard (regex avoids embedding literal forbidden tokens).
const FORBIDDEN_AR_ENV_RE = /(?:INT8|FP8|COMPRESS(?:ED)?)[_-]*(?:AR|ALL[_-]*REDUCE)|(?:AR|ALL[_-]*REDUCE)[_-]*(?:INT8|FP8|COMPRESS(?:ED)?)/i;

const FLAG_ALIASES = new Map([
  ["-tp", "--tensor-parallel-size"],
  ["-dcp", "--decode-context-parallel-size"],
  ["-ep", "--expert-parallel-size"],
  ["-dp", "--data-parallel-size"],
  ["-q", "--quantization"],
]);

const FORWARDED_PROFILE_ENV = Object.freeze([
  "NCCL_P2P_LEVEL",
  "NCCL_P2P_DISABLE",
  "NCCL_SHM_DISABLE",
  "NCCL_IB_DISABLE",
  "NCCL_NET",
  "NCCL_SOCKET_IFNAME",
  "NCCL_BUFFSIZE",
  "NCCL_DEBUG",
  "CUDA_DEVICE_ORDER",
  "VLLM_SM75_OVERRIDES",
  "SM75_PACK_CACHE_DIR",
  "SM75_SSD_CACHE_DIR",
  "SM75_PLE_RAM_MODE",
  "SM75_PREFILL_CHUNK_12K",
  "SM75_IMAGE_EMBED_CACHE_MB",
  "SM75_MOE_PREFILL_ACCUM",
  "SM75_ENABLE_P2P_DMA",
  "SM75_PREFILL_WS_MB",
  "SM75_SPEC_ADAPTIVE",
]);

function isAutoOrBlank(value) {
  if (value === undefined || value === null) return true;
  const raw = String(value).trim().toLowerCase();
  return raw === "" || raw === "auto";
}

function isMuseModelKey(modelKey) {
  const k = String(modelKey ?? "").trim().toLowerCase();
  return k === "muse" || k === "muse_glimmer" || k.includes("muse") || k.includes("glimmer");
}

function tpBucket(tp) {
  const n = Number(tp) || 4;
  if (n >= 8) return 8;
  if (n >= 4) return 4;
  if (n >= 2) return 2;
  return 1;
}

function normalizeVramTierKey(vramTier) {
  const t = String(vramTier ?? "").trim().toLowerCase();
  if (t === "11g" || t === "24g" || t === "16g") return t;
  return "16g";
}

function resolveVramTier(opts = {}) {
  let perGpuMiB = null;
  if (opts?.totalMiB != null && Number.isFinite(Number(opts.totalMiB)) && Number(opts.totalMiB) > 0) {
    perGpuMiB = Number(opts.totalMiB);
  } else if (Array.isArray(opts?.gpus) && opts.gpus.length) {
    const vals = opts.gpus.map((g) => Number(g?.totalMiB)).filter((n) => Number.isFinite(n) && n > 0);
    if (vals.length) perGpuMiB = Math.min(...vals);
  }
  if (perGpuMiB == null) return "16g";
  if (perGpuMiB <= 12288) return "11g";
  if (perGpuMiB <= 19456) return "16g";
  return "24g";
}

export function recommendedMaxImagesPerPrompt(modelKey, { tp = 4, vramTier = "16g", seqs = 1, weight } = {}) {
  void weight;
  const muse = isMuseModelKey(modelKey);
  const tier = normalizeVramTierKey(vramTier);
  const bucket = tpBucket(tp);
  const seqNum = Number(seqs);
  const lowSeq = !Number.isFinite(seqNum) || seqNum <= 2;

  if (tier === "11g") {
    if (muse) return bucket === 1 ? 4 : bucket === 2 ? 8 : bucket === 4 ? 16 : 32;
    return bucket === 1 ? 8 : bucket === 2 ? 16 : bucket === 4 ? 32 : 48;
  }
  if (tier === "24g") {
    if (muse) return bucket === 1 ? 16 : bucket === 2 ? 32 : bucket === 4 ? 64 : 96;
    return bucket === 1 ? 32 : bucket === 2 ? 48 : bucket === 4 ? 64 : 128;
  }
  if (muse) {
    if (bucket === 1) return 8;
    if (bucket === 2) return 16;
    if (bucket === 4) return lowSeq ? 32 : 16;
    return 64;
  }
  if (bucket === 1) return 16;
  if (bucket === 2) return 32;
  if (bucket === 4) return lowSeq ? 64 : 32;
  return 64;
}

export function recommendedVideoConfig(modelKey, { tp = 4, vramTier = "16g", seqs = 1, weight } = {}) {
  void weight;
  if (isMuseModelKey(modelKey)) {
    return { maxVideos: 0, videoFps: 2, videoMaxFrames: 16 };
  }
  const tier = normalizeVramTierKey(vramTier);
  const bucket = tpBucket(tp);
  const seqNum = Number(seqs);
  const lowSeq = !Number.isFinite(seqNum) || seqNum <= 2;

  if (tier === "11g") {
    if (bucket === 1) return { maxVideos: 1, videoFps: 2, videoMaxFrames: 8 };
    if (bucket === 2) return { maxVideos: 1, videoFps: 2, videoMaxFrames: 16 };
    if (bucket === 4) return { maxVideos: 2, videoFps: 2, videoMaxFrames: 24 };
    return { maxVideos: 2, videoFps: 2, videoMaxFrames: 32 };
  }
  if (tier === "24g") {
    if (bucket === 1) return { maxVideos: 2, videoFps: 2, videoMaxFrames: 32 };
    if (bucket === 2) return { maxVideos: 2, videoFps: 2, videoMaxFrames: 32 };
    return { maxVideos: 4, videoFps: 2, videoMaxFrames: 64 };
  }
  if (bucket === 1) return { maxVideos: 1, videoFps: 2, videoMaxFrames: 16 };
  if (bucket === 2) return { maxVideos: 2, videoFps: 2, videoMaxFrames: 24 };
  if (bucket === 4) return { maxVideos: 2, videoFps: 2, videoMaxFrames: lowSeq ? 32 : 16 };
  return { maxVideos: 4, videoFps: 2, videoMaxFrames: 64 };
}

export function normalizeMaxImagesPerPrompt(value, fallback = 64) {
  if (isAutoOrBlank(value)) return fallback;
  const n = Number(value);
  if (!Number.isSafeInteger(n) || n < 1 || n > 128) {
    throw new Error(`每请求最大图片数无效: ${value} (须为 1..128 的整数)`);
  }
  return n;
}

export function normalizeMaxVideosPerPrompt(value, fallback = 2) {
  if (isAutoOrBlank(value)) return fallback;
  const n = Number(value);
  if (!Number.isSafeInteger(n) || n < 0 || n > 8) {
    throw new Error(`每请求最大视频数无效: ${value} (须为 0..8 的整数)`);
  }
  return n;
}

export function normalizeVideoFps(value, fallback = 2) {
  if (isAutoOrBlank(value)) return fallback;
  const n = Number(value);
  if (!Number.isFinite(n) || n < 0.25 || n > 8) {
    throw new Error(`视频采样帧率无效: ${value} (须在 0.25..8.0 之间)`);
  }
  return n;
}

export function normalizeVideoMaxFrames(value, fallback = 32) {
  if (isAutoOrBlank(value)) return fallback;
  const n = Number(value);
  if (!Number.isSafeInteger(n) || n < 4 || n > 128) {
    throw new Error(`单个视频最大帧数无效: ${value} (须为 4..128 的整数)`);
  }
  return n;
}

/**
 * Normalize and validate an engine runtime selector (supports `sm75-rt` only).
 */
export function normalizeEngineRuntime(value, fallback = DEFAULT_ENGINE_RUNTIME) {
  const raw = String(value ?? "").trim().toLowerCase();
  if (!raw) return fallback;
  if (raw === "sm75-rt" || raw === "sm75_rt" || raw === "rust" || raw === "rt") {
    return "sm75-rt";
  }
  throw new Error(`未知或不支持的推理引擎运行时: ${value}（仅支持 sm75-rt）`);
}

/**
 * Resolve effective engine runtime for a profile (always `sm75-rt`).
 */
export function resolveEngineRuntime(profile, env = process.env) {
  if (profile?.engineRuntime) {
    const raw = String(profile.engineRuntime).trim().toLowerCase();
    // Legacy saved JSON profiles from v0.1.8 may still carry "vllm"; transparently run on sm75-rt.
    if (raw === "vllm" || raw === "python") return "sm75-rt";
    return normalizeEngineRuntime(profile.engineRuntime);
  }
  if (profile?.env?.SM75_ENGINE_RUNTIME) {
    const raw = String(profile.env.SM75_ENGINE_RUNTIME).trim().toLowerCase();
    if (raw === "vllm" || raw === "python") return "sm75-rt";
    return normalizeEngineRuntime(profile.env.SM75_ENGINE_RUNTIME);
  }
  if (env?.SM75_ENGINE_RUNTIME) {
    const raw = String(env.SM75_ENGINE_RUNTIME).trim().toLowerCase();
    if (raw === "vllm" || raw === "python") return "sm75-rt";
    return normalizeEngineRuntime(env.SM75_ENGINE_RUNTIME);
  }
  return DEFAULT_ENGINE_RUNTIME;
}

export function resolveSm75RtBin(preferred = null) {
  const candidates = [
    preferred,
    process.env.SM75_RT_BIN,
    DEFAULT_SM75_RT_BIN,
    "/opt/vllm-sm75/bin/sm75-rt",
  ].filter(Boolean);
  for (const cand of candidates) {
    if (fs.existsSync(cand)) return cand;
  }
  return candidates[0] || DEFAULT_SM75_RT_BIN;
}

function readArg(args, flag, fallback = null) {
  let found = fallback;
  for (let i = 1; i < args.length; i++) {
    const token = String(args[i]);
    const eq = token.indexOf("=");
    const rawFlag = (eq >= 0 ? token.slice(0, eq) : token).replaceAll("_", "-");
    const canon = FLAG_ALIASES.get(rawFlag) ?? rawFlag;
    if (canon !== flag) continue;
    found = eq >= 0 ? token.slice(eq + 1) : args[i + 1];
  }
  return found;
}

function hasBoolFlag(args, flag) {
  return args.some((a) => String(a).replaceAll("_", "-") === flag);
}

function parseJsonSafe(raw, fallback = null) {
  if (!raw || typeof raw !== "string") return fallback;
  try {
    return JSON.parse(raw);
  } catch {
    return fallback;
  }
}

export function resolveArch(profile, args = Array.isArray(profile?.args) ? profile.args : []) {
  const family = String(profile?.modelFamily || "").toLowerCase();
  if (family === "muse_glimmer" || family.includes("muse") || family.includes("glimmer")) {
    return "muse_glimmer";
  }
  if (family.includes("qwen3_5") || family.includes("qwen38")) return "qwen38";
  if (family.includes("qwen4")) return "qwen4";
  const modelPath = String(args[0] || profile?.defaultModel || profile?.name || "").toLowerCase();
  if (modelPath.includes("muse") || modelPath.includes("glimmer")) {
    return "muse_glimmer";
  }
  if (modelPath.includes("qwen3.8") || modelPath.includes("qwen38") || modelPath.includes("27b")) {
    return "qwen38";
  }
  return "qwen4";
}

function resolveQuant(profile, args) {
  const fmt = String(profile?.format || "").toLowerCase();
  if (fmt === "nvfp4") return "nvfp4";
  if (fmt === "fp8") return "fp8";
  const q = String(readArg(args, "--quantization", "")).toLowerCase();
  if (q.includes("nvfp4") || q.includes("fp4") || q.includes("modelopt")) return "nvfp4";
  const modelPath = String(args[0] || profile?.name || "").toLowerCase();
  if (modelPath.includes("nvfp4")) return "nvfp4";
  return "fp8";
}

function normalizeQuantMode(raw, allowed, fallback) {
  const v = String(raw ?? "").trim().toLowerCase().replaceAll("_", "-");
  if (!v) return fallback;
  if (v === "int8") return "int8-group128";
  if (allowed.includes(v)) return v;
  return fallback;
}

function resolveDenseQuant(profile, args) {
  const raw =
    readArg(args, "--dense-quant") ??
    profile?.denseQuant ??
    profile?.env?.SM75_DENSE_QUANT;
  return normalizeQuantMode(raw, DENSE_QUANT_MODES, "int8-group128");
}

function resolveLmHeadQuant(profile, args) {
  const raw =
    readArg(args, "--lm-head-quant") ??
    profile?.lmHeadQuant ??
    profile?.env?.SM75_LM_HEAD_QUANT;
  return normalizeQuantMode(raw, LM_HEAD_QUANT_MODES, "w8a16");
}

export function resolveKvDtype(
  profile,
  args = Array.isArray(profile?.args) ? profile.args : [],
  arch = resolveArch(profile, args),
) {
  const env = profile?.env || {};
  const explicit = String(readArg(args, "--kv-cache-dtype", "")).toLowerCase();
  if (explicit.includes("nvfp4") || explicit.includes("fp4")) return "nvfp4";
  if (explicit.includes("fp8")) return "fp8";
  if (explicit === "fp16" || explicit === "half" || explicit === "float16") return "fp16";

  const layout = String(env.VLLM_KV_CACHE_LAYOUT || "").toLowerCase();
  if (layout.includes("nvfp4") || env.VLLM_SM75_QSA_NVFP4_MAIN_KV === "1") return "nvfp4";
  if (env.VLLM_SM75_QSA_FP8_MAIN_KV === "1" || layout.includes("fp8")) return "fp8";
  return "fp8";
}

export function resolveParser(
  profile,
  args = Array.isArray(profile?.args) ? profile.args : [],
  arch = resolveArch(profile, args),
) {
  const directParser = String(readArg(args, "--parser", "") || "").toLowerCase();
  const toolParser = String(readArg(args, "--tool-call-parser", "") || "").toLowerCase();
  const reasoningParser = String(readArg(args, "--reasoning-parser", "") || "").toLowerCase();
  const combined = directParser || toolParser || reasoningParser;
  if (combined.includes("muse") || combined.includes("glimmer")) return "muse_glimmer";
  if (combined.includes("coder")) return "qwen3-coder";
  if (combined.includes("qwen4")) return "qwen4";
  return arch === "muse_glimmer" ? "muse_glimmer" : "qwen4";
}

export function resolveVisionMode(
  profile,
  args = Array.isArray(profile?.args) ? profile.args : [],
  arch = resolveArch(profile, args),
) {
  const cliVision = String(readArg(args, "--vision", "") ?? "").trim().toLowerCase();
  if (["off", "0", "false", "no", "disabled"].includes(cliVision)) return "0";
  if (cliVision === "ephemeral") return "ephemeral";
  if (cliVision === "resident") return "resident";
  if (["on", "1", "true", "yes"].includes(cliVision)) return "ephemeral";
  if (profile?.disableVision === true || profile?.vision === "off" || profile?.vision === false) {
    return "0";
  }
  const propRaw = String(profile?.visionResidencyMode ?? "").trim().toLowerCase();
  if (["off", "0", "false", "no", "disabled"].includes(propRaw)) return "0";
  if (propRaw === "resident") return "resident";
  if (propRaw === "ephemeral") return "ephemeral";
  const envRaw = String(profile?.env?.SM75_VISION ?? "").trim().toLowerCase();
  if (["0", "off", "false", "no", "disabled"].includes(envRaw)) return "0";
  if (envRaw === "ephemeral") return "ephemeral";
  if (envRaw === "resident") return "resident";
  return "ephemeral";
}

function resolveSsdCacheConfig(profile, args) {
  const rawDir =
    readArg(args, "--ssd-cache-dir") ??
    profile?.ssdCacheDir ??
    profile?.env?.SM75_SSD_CACHE_DIR ??
    "";
  const dir = String(rawDir).trim();
  if (!dir) return { dir: "", maxGb: null };
  if (/[\0\r\n]/.test(dir)) {
    throw new Error("ssdCacheDir 包含非法控制字符");
  }
  const rawMax = readArg(args, "--ssd-cache-max-gb") ?? profile?.ssdCacheMaxGb;
  if (rawMax == null || rawMax === "") {
    return { dir, maxGb: DEFAULT_SSD_CACHE_MAX_GB };
  }
  const maxGb = Number(rawMax);
  if (!Number.isSafeInteger(maxGb) || maxGb < 1) {
    throw new Error("ssdCacheMaxGb 须为大于等于 1 的整数（GiB）");
  }
  return { dir, maxGb };
}

function resolvePleRamConfig(profile) {
  const raw = String(profile?.pleRamMode ?? profile?.env?.SM75_PLE_RAM_MODE ?? "")
    .trim()
    .toLowerCase();
  if (!raw || raw === "auto") return { mode: "auto", envVal: "auto", explicit: raw !== "" };
  if (["ram", "1", "true", "on"].includes(raw)) return { mode: "ram", envVal: "ram", explicit: true };
  if (["disk", "mmap", "0", "false", "off"].includes(raw)) return { mode: "disk", envVal: "mmap", explicit: true };
  return { mode: "auto", envVal: "auto", explicit: false };
}

function resolvePrefillChunkConfig(profile, args, arch) {
  if (arch === "muse_glimmer") {
    return { mode: "locked_2048", flagVal: "0", locked: true };
  }
  const raw = String(
    readArg(args, "--prefill-chunk-12k") ??
      profile?.prefillChunkMode ??
      profile?.env?.SM75_PREFILL_CHUNK_12K ??
      "",
  )
    .trim()
    .toLowerCase();
  if (!raw || raw === "auto") return { mode: "auto", flagVal: "auto", locked: false };
  if (["12288", "12k", "1", "true", "on"].includes(raw)) return { mode: "12288", flagVal: "1", locked: false };
  if (["5120", "5k", "0", "false", "off"].includes(raw)) return { mode: "5120", flagVal: "0", locked: false };
  return { mode: "auto", flagVal: "auto", locked: false };
}

function resolveImageEmbedCacheMb(profile, args) {
  const raw =
    readArg(args, "--image-embed-cache-mb") ??
    profile?.imageEmbedCacheMb ??
    profile?.env?.SM75_IMAGE_EMBED_CACHE_MB;
  if (raw == null || raw === "") return DEFAULT_IMAGE_EMBED_CACHE_MB;
  const mb = Number(raw);
  if (!Number.isSafeInteger(mb) || mb < 0) {
    throw new Error("imageEmbedCacheMb 须为大于等于 0 的整数（MiB）");
  }
  return mb;
}

function isForbiddenArEnvKey(key) {
  return FORBIDDEN_AR_ENV_RE.test(String(key ?? ""));
}

function resolveCpuOffloadGiB(profile, args) {
  const direct = readArg(args, "--cpu-kv-offload-gib");
  if (direct != null && direct !== "" && Number.isFinite(Number(direct))) {
    return Number(direct);
  }
  const shortcut = readArg(args, "--kv-offloading-size");
  if (shortcut != null && shortcut !== "" && Number.isFinite(Number(shortcut))) {
    return Number(shortcut);
  }
  const transfer = parseJsonSafe(readArg(args, "--kv-transfer-config"));
  const bytes = Number(transfer?.kv_connector_extra_config?.cpu_bytes_to_use);
  if (Number.isFinite(bytes) && bytes >= 0) {
    return Math.round((bytes / (1024 ** 3)) * 100) / 100;
  }
  if (profile?.cardEditor?.manual?.cache === "none") {
    return 0;
  }
  return 16;
}

function isVisionDisabled(profile, args) {
  return resolveVisionMode(profile, args) === "0";
}

function parseOptionalBool(raw) {
  const v = String(raw ?? "").trim().toLowerCase();
  if (["0", "false", "no", "off"].includes(v)) return false;
  if (["1", "true", "yes", "on"].includes(v)) return true;
  return null;
}

export function resolveSpecConfig(args, arch = null, env = {}) {
  const directMethod = String(
    readArg(args, "--speculative-method") ?? readArg(args, "--spec-method", "")
  ).toLowerCase();
  const adaptiveFlag = parseOptionalBool(readArg(args, "--spec-adaptive"));
  const adaptiveEnv = parseOptionalBool(env?.SM75_SPEC_ADAPTIVE);
  if (directMethod) {
    const numSpecRaw = readArg(args, "--num-speculative-tokens") ?? readArg(args, "--num-spec-tokens");
    const numSpec = numSpecRaw != null && Number.isSafeInteger(Number(numSpecRaw))
      ? Number(numSpecRaw)
      : null;
    const draftModel = readArg(args, "--speculative-draft-model") ?? readArg(args, "--draft-model");
    if (directMethod === "off" || directMethod === "none") {
      return { method: "off", draftModel: null, numSpecTokens: null, adaptive: false };
    }
    if (directMethod === "mtp") {
      return { method: "mtp", draftModel: null, numSpecTokens: numSpec ?? 4, adaptive: false };
    }
    if (directMethod === "dflash" || directMethod === "dflash2") {
      const isMuseDraft = arch === "muse_glimmer" || /muse|assistant/i.test(String(draftModel || ""));
      return {
        method: "dflash2",
        draftModel: draftModel || null,
        numSpecTokens: numSpec ?? (isMuseDraft ? 15 : 7),
        adaptive: isMuseDraft ? (adaptiveFlag ?? adaptiveEnv ?? true) : false,
      };
    }
    if (directMethod === "dspark") {
      return { method: "dspark", draftModel: draftModel || null, numSpecTokens: numSpec ?? 7, adaptive: false };
    }
  }
  const spec = parseJsonSafe(readArg(args, "--speculative-config"));
  if (!spec || typeof spec !== "object") {
    return { method: "off", draftModel: null, numSpecTokens: null, adaptive: false };
  }
  const rawMethod = String(spec.method || "").toLowerCase();
  const numSpec = Number.isSafeInteger(Number(spec.num_speculative_tokens))
    ? Number(spec.num_speculative_tokens)
    : null;
  if (rawMethod === "mtp" || rawMethod === "qwen3_5_mtp") {
    return { method: "mtp", draftModel: null, numSpecTokens: numSpec ?? 4, adaptive: false };
  }
  if (rawMethod === "dflash" || rawMethod === "dflash2") {
    const isMuseDraft = arch === "muse_glimmer" || /muse|assistant/i.test(String(spec.model || ""));
    const specAdaptive = typeof spec.enable_adaptive_verification === "boolean"
      ? spec.enable_adaptive_verification
      : null;
    return {
      method: "dflash2",
      draftModel: spec.model || null,
      numSpecTokens: numSpec ?? (isMuseDraft ? 15 : 7),
      adaptive: isMuseDraft ? (adaptiveFlag ?? adaptiveEnv ?? specAdaptive ?? true) : false,
    };
  }
  if (rawMethod === "dspark") {
    return { method: "dspark", draftModel: spec.model || null, numSpecTokens: numSpec ?? 7, adaptive: false };
  }
  return { method: "off", draftModel: null, numSpecTokens: null, adaptive: false };
}

/**
 * Validate SM75-RT profile constraints for `public/card-rules.mjs` / `card-store.mjs`.
 * Returns `null` if valid, or a Chinese user-facing error message if invalid.
 */
export function validateDualEngineProfile(profile, selection = {}) {
  try {
    normalizeEngineRuntime(selection.engineRuntime ?? profile?.engineRuntime);
  } catch (err) {
    return err.message;
  }

  const args = Array.isArray(profile?.args) ? profile.args : [];
  const fmt = resolveQuant(profile, args);
  if (!["fp8", "nvfp4"].includes(fmt)) {
    return "sm75-rt 仅支持 FP8 或 NVFP4 权重";
  }
  if (selection.cache === "lmcache" || profile?.lmcache?.enabled) {
    return "已内置原生 CPU KV 卸载，请关闭外部 LMCache 服务后再启用";
  }
  const tp = Number(selection.tp ?? readArg(args, "--tensor-parallel-size", "4"));
  if (![1, 2, 4, 8].includes(tp)) {
    return "sm75-rt 并行卡数（TP）须为 1、2、4 或 8";
  }
  const dp = Number(selection.dp ?? readArg(args, "--data-parallel-size", "1"));
  if (![1, 2, 4].includes(dp)) {
    return "sm75-rt 数据并行（DP）须为 1、2 或 4";
  }
  if (tp * dp > 8) {
    return "sm75-rt 并行总卡数（TP × DP）不能超过 8";
  }
  if (selection.denseQuant !== undefined && !DENSE_QUANT_MODES.includes(String(selection.denseQuant))) {
    return "dense 量化模式须为 int8-group128、w8a16 或 fp16";
  }
  if (selection.lmHeadQuant !== undefined && !LM_HEAD_QUANT_MODES.includes(String(selection.lmHeadQuant))) {
    return "lm_head 量化模式须为 w8a16、fp16 或 int8-group128";
  }
  const checkEnv = (envObj) => {
    if (!envObj || typeof envObj !== "object") return null;
    for (const k of Object.keys(envObj)) {
      if (isForbiddenArEnvKey(k)) {
        return `禁止启用有损压缩集合通信环境变量: ${k}`;
      }
    }
    return null;
  };
  const arErr = checkEnv(profile?.env) || checkEnv(selection?.env);
  if (arErr) return arErr;
  const accumRaw = selection.moePrefillAccum ?? profile?.env?.SM75_MOE_PREFILL_ACCUM;
  if (accumRaw !== undefined && accumRaw !== null && String(accumRaw).trim() !== "" && String(accumRaw).trim().toLowerCase() !== "fp32") {
    return "SM75_MOE_PREFILL_ACCUM 仅允许无损默认值 fp32";
  }
  const ssdDir = String(selection.ssdCacheDir ?? profile?.ssdCacheDir ?? profile?.env?.SM75_SSD_CACHE_DIR ?? "").trim();
  if (ssdDir) {
    if (/[\0\r\n]/.test(ssdDir)) return "SSD 缓存目录包含非法控制字符";
    const maxGbRaw = selection.ssdCacheMaxGb ?? profile?.ssdCacheMaxGb;
    if (maxGbRaw !== undefined && maxGbRaw !== null && maxGbRaw !== "") {
      const maxGb = Number(maxGbRaw);
      if (!Number.isSafeInteger(maxGb) || maxGb < 1) {
        return "SSD 缓存配额上限须为大于等于 1 的整数（GiB）";
      }
    }
  }
  const pleRaw = selection.pleRamMode ?? profile?.pleRamMode ?? profile?.env?.SM75_PLE_RAM_MODE;
  if (pleRaw !== undefined && pleRaw !== null && String(pleRaw).trim() !== "") {
    const pv = String(pleRaw).trim().toLowerCase();
    if (!["auto", "ram", "disk", "mmap", "0", "1", "true", "false", "on", "off"].includes(pv)) {
      return "PLE 驻留策略须为 auto、ram 或 disk";
    }
  }
  const visRaw = selection.visionResidencyMode ?? profile?.visionResidencyMode;
  if (visRaw !== undefined && visRaw !== null && String(visRaw).trim() !== "") {
    const vv = String(visRaw).trim().toLowerCase();
    if (!["auto", "ephemeral", "resident", "off", "0", "1", "true", "false", "on", "no", "yes", "disabled"].includes(vv)) {
      return "视觉驻留模式须为 ephemeral、resident 或 off";
    }
  }
  const imgMbRaw = selection.imageEmbedCacheMb ?? profile?.imageEmbedCacheMb ?? profile?.env?.SM75_IMAGE_EMBED_CACHE_MB;
  if (imgMbRaw !== undefined && imgMbRaw !== null && imgMbRaw !== "") {
    const mb = Number(imgMbRaw);
    if (!Number.isSafeInteger(mb) || mb < 0) {
      return "图像特征缓存大小须为大于等于 0 的整数（MiB）";
    }
  }
  try {
    const maxImgRaw = selection.maxImagesPerPrompt ?? profile?.maxImagesPerPrompt ?? readArg(args, "--max-images-per-prompt");
    if (!isAutoOrBlank(maxImgRaw)) normalizeMaxImagesPerPrompt(maxImgRaw);
    const maxVidRaw = selection.maxVideosPerPrompt ?? profile?.maxVideosPerPrompt ?? readArg(args, "--max-videos-per-prompt");
    if (!isAutoOrBlank(maxVidRaw)) normalizeMaxVideosPerPrompt(maxVidRaw);
    const vidFpsRaw = selection.videoFps ?? profile?.videoFps ?? readArg(args, "--video-fps");
    if (!isAutoOrBlank(vidFpsRaw)) normalizeVideoFps(vidFpsRaw);
    const vidFramesRaw = selection.videoMaxFrames ?? profile?.videoMaxFrames ?? readArg(args, "--video-max-frames");
    if (!isAutoOrBlank(vidFramesRaw)) normalizeVideoMaxFrames(vidFramesRaw);
  } catch (err) {
    return err.message;
  }
  return null;
}

/**
 * Translate an Ultra profile directly into a `/usr/local/bin/sm75-rt` spawn plan.
 * Keeps `VLLM_API_KEY` strictly in `env` (never in argv), matching Ultra's secret policy.
 */
export function buildSm75RtLaunchPlan(profile, options = {}) {
  const args = Array.isArray(profile?.args) ? profile.args.map(String) : [];
  const modelPath = args[0] || "";
  if (!modelPath) {
    throw new Error("profile.args[0] 缺少模型路径");
  }

  const bin = options.bin || process.env.SM75_RT_BIN || DEFAULT_SM75_RT_BIN;
  const port = Number(options.port ?? profile?.port ?? readArg(args, "--port", "8000")) || 8000;
  const host = String(options.host ?? readArg(args, "--host", "0.0.0.0"));
  const arch = resolveArch(profile, args);
  const quant = resolveQuant(profile, args);
  const denseQuant = resolveDenseQuant(profile, args);
  const lmHeadQuant = resolveLmHeadQuant(profile, args);
  const kvDtype = resolveKvDtype(profile, args, arch);
  const servedName =
    readArg(args, "--served-model-name") ||
    path.basename(modelPath) ||
    (arch === "muse_glimmer" ? "Muse-Glimmer-1.5-30B-NVFP4" : "Qwen4-35B-A3B-NVFP4");

  const rawMaxLen = readArg(args, "--max-model-len", "-1");
  const maxModelLen = rawMaxLen === "auto" || rawMaxLen == null ? "-1" : String(rawMaxLen);
  const maxNumSeqs = readArg(args, "--max-num-seqs", "4");
  const rawMaxBatched = readArg(args, "--max-num-batched-tokens");
  let maxBatched = rawMaxBatched != null && rawMaxBatched !== ""
    ? String(rawMaxBatched)
    : (arch === "qwen4" ? "5120" : arch === "muse_glimmer" ? "2048" : "4096");
  // SWA-2048 ring safety guard: always cap Muse-Glimmer prefill chunk <= 2048.
  if (arch === "muse_glimmer") {
    const parsedBatch = Number(maxBatched);
    maxBatched = Number.isFinite(parsedBatch) && parsedBatch > 0 && parsedBatch <= 2048
      ? String(Math.floor(parsedBatch))
      : "2048";
  }
  const ssdCache = resolveSsdCacheConfig(profile, args);
  const pleRam = resolvePleRamConfig(profile);
  const prefillChunk = resolvePrefillChunkConfig(profile, args, arch);
  const imageEmbedCacheMb = resolveImageEmbedCacheMb(profile, args);
  const longPrefillRaw = readArg(args, "--long-prefill-token-threshold");
  let longPrefill = longPrefillRaw != null && longPrefillRaw !== "" && Number.isFinite(Number(longPrefillRaw))
    ? String(Number(longPrefillRaw))
    : (Number(maxNumSeqs) <= 1 ? "0" : (arch === "qwen4" ? "1920" : "2048"));
  if (arch === "muse_glimmer" && Number(longPrefill) > Number(maxBatched)) {
    longPrefill = maxBatched;
  }
  const gpuUtil = readArg(args, "--gpu-memory-utilization", "0.91");
  const cpuGiB = resolveCpuOffloadGiB(profile, args);

  const tp = Number(readArg(args, "--tensor-parallel-size", "4")) || 4;
  const epExplicit = readArg(args, "--expert-parallel-size");
  const ep = epExplicit != null && epExplicit !== "" && Number.isFinite(Number(epExplicit))
    ? Math.max(1, Number(epExplicit))
    : hasBoolFlag(args, "--no-enable-expert-parallel")
      ? 1
      : (arch === "qwen4" ? (tp >= 8 ? 4 : tp) : 1);
  const dcpExplicit = readArg(args, "--decode-context-parallel-size");
  const dcp = dcpExplicit != null && dcpExplicit !== "" && Number.isFinite(Number(dcpExplicit))
    ? Math.max(1, Number(dcpExplicit))
    : (arch === "qwen4" ? (tp >= 8 ? 4 : tp >= 4 ? 2 : 1) : arch === "muse_glimmer" ? 1 : (tp >= 8 ? 4 : 1));
  const dp = Number(readArg(args, "--data-parallel-size", "1")) || 1;

  const directMoeTopK = readArg(args, "--moe-top-k");
  const hfOverrides = parseJsonSafe(readArg(args, "--hf-overrides"), {});
  const moeTopK =
    directMoeTopK ??
    hfOverrides?.num_experts_per_tok ??
    hfOverrides?.text_config?.num_experts_per_tok ??
    null;

  const spec = resolveSpecConfig(args, arch, profile?.env);
  const visionMode = resolveVisionMode(profile, args, arch);
  const parser = resolveParser(profile, args, arch);
  const manualBatchPinned =
    profile?.cardEditor?.manual?.batch !== undefined &&
    profile?.cardEditor?.manual?.batch !== null &&
    String(profile?.cardEditor?.manual?.batch).trim() !== "";
  const defaultQwen4BatchSizes = new Set(["5120", "6400", "9216", "10240", "11520"]);
  const omitMaxBatched =
    arch === "qwen4" &&
    tp >= 4 &&
    prefillChunk.mode === "auto" &&
    !manualBatchPinned &&
    (rawMaxBatched == null || rawMaxBatched === "" || defaultQwen4BatchSizes.has(String(rawMaxBatched)));
  if (
    arch === "qwen4" &&
    tp >= 4 &&
    prefillChunk.mode === "12288" &&
    !manualBatchPinned &&
    (rawMaxBatched == null || rawMaxBatched === "" || defaultQwen4BatchSizes.has(String(rawMaxBatched)))
  ) {
    maxBatched = "12288";
  }
  const vramTier = resolveVramTier({
    totalMiB: options?.totalMiB ?? profile?.totalMiB,
    gpus: options?.gpus ?? profile?.gpus,
  });
  const recMaxImages = recommendedMaxImagesPerPrompt(arch, {
    tp,
    vramTier,
    seqs: Number(maxNumSeqs) || 1,
    weight: quant,
  });
  const recVideo = recommendedVideoConfig(arch, {
    tp,
    vramTier,
    seqs: Number(maxNumSeqs) || 1,
    weight: quant,
  });
  const mm = parseJsonSafe(readArg(args, "--limit-mm-per-prompt"));
  const directMaxImages = readArg(args, "--max-images-per-prompt");
  let parsedMaxImages = null;
  if (!isAutoOrBlank(directMaxImages) && Number.isSafeInteger(Number(directMaxImages)) && Number(directMaxImages) >= 0) {
    parsedMaxImages = Number(directMaxImages);
  } else if (!isAutoOrBlank(profile?.maxImagesPerPrompt) && Number.isSafeInteger(Number(profile.maxImagesPerPrompt)) && Number(profile.maxImagesPerPrompt) >= 0) {
    parsedMaxImages = Number(profile.maxImagesPerPrompt);
  } else if (mm && typeof mm === "object" && Object.hasOwn(mm, "image") && mm.image !== null && mm.image !== "") {
    const img = Number(typeof mm.image === "object" ? mm.image?.count : mm.image);
    if (Number.isSafeInteger(img) && img >= 0) parsedMaxImages = img;
  }
  let visionDisabledByLimit = false;
  let maxImages = String(recMaxImages);
  if (parsedMaxImages === 0) {
    visionDisabledByLimit = true;
    maxImages = String(recMaxImages);
  } else if (parsedMaxImages != null && parsedMaxImages > 0) {
    maxImages = String(Math.min(128, Math.max(1, parsedMaxImages)));
  }
  const effectiveVisionMode = visionDisabledByLimit ? "0" : visionMode;
  const visionResidencyMode = effectiveVisionMode === "0" ? "off" : effectiveVisionMode;
  const visionDisabled = effectiveVisionMode === "0";

  const directMaxVideos = readArg(args, "--max-videos-per-prompt");
  let parsedMaxVideos = null;
  if (!isAutoOrBlank(directMaxVideos) && Number.isSafeInteger(Number(directMaxVideos)) && Number(directMaxVideos) >= 0) {
    parsedMaxVideos = Number(directMaxVideos);
  } else if (!isAutoOrBlank(profile?.maxVideosPerPrompt) && Number.isSafeInteger(Number(profile.maxVideosPerPrompt)) && Number(profile.maxVideosPerPrompt) >= 0) {
    parsedMaxVideos = Number(profile.maxVideosPerPrompt);
  } else if (mm && typeof mm === "object" && Object.hasOwn(mm, "video") && mm.video !== null && mm.video !== "") {
    const vid = Number(typeof mm.video === "object" ? mm.video?.count : mm.video);
    if (Number.isSafeInteger(vid) && vid >= 0) parsedMaxVideos = vid;
  }
  const maxVideosNum = visionDisabled
    ? 0
    : (parsedMaxVideos != null ? Math.min(8, Math.max(0, parsedMaxVideos)) : recVideo.maxVideos);

  const directVideoFps = readArg(args, "--video-fps");
  const rawVideoFps = !isAutoOrBlank(directVideoFps) ? Number(directVideoFps)
    : !isAutoOrBlank(profile?.videoFps) ? Number(profile.videoFps)
    : NaN;
  const videoFps = Number.isFinite(rawVideoFps) && rawVideoFps > 0
    ? Math.min(8, Math.max(0.25, rawVideoFps))
    : recVideo.videoFps;

  const directVideoMaxFrames = readArg(args, "--video-max-frames");
  const rawVideoMaxFrames = !isAutoOrBlank(directVideoMaxFrames) ? Number(directVideoMaxFrames)
    : !isAutoOrBlank(profile?.videoMaxFrames) ? Number(profile.videoMaxFrames)
    : NaN;
  const videoMaxFrames = Number.isSafeInteger(rawVideoMaxFrames) && rawVideoMaxFrames > 0
    ? Math.min(128, Math.max(4, rawVideoMaxFrames))
    : recVideo.videoMaxFrames;

  const cliArgs = [
    "--model", modelPath,
    "--served-model-name", servedName,
    "--arch", arch,
    "--quant", quant,
    "--dense-quant", denseQuant,
    "--lm-head-quant", lmHeadQuant,
    "--kv-cache-dtype", kvDtype,
    "--max-model-len", maxModelLen,
    "--max-num-seqs", String(maxNumSeqs),
    ...(omitMaxBatched ? [] : ["--max-num-batched-tokens", String(maxBatched)]),
    "--long-prefill-token-threshold", String(longPrefill),
    ...(arch === "muse_glimmer" ? [] : ["--prefill-chunk-12k", prefillChunk.flagVal]),
    "--gpu-memory-utilization", String(gpuUtil),
    "--cpu-kv-offload-gib", String(cpuGiB),
    "--image-embed-cache-mb", String(imageEmbedCacheMb),
    ...(arch === "muse_glimmer"
      ? ["--speculative-method", spec.method]
      : ["--spec-method", spec.method]),
    "--tp", String(tp),
    "--ep", String(ep),
    "--dcp", String(dcp),
    "--dp", String(dp),
    "--max-images-per-prompt", maxImages,
    "--max-videos-per-prompt", String(maxVideosNum),
    ...(!visionDisabled && maxVideosNum > 0
      ? [
          "--video-fps", String(videoFps),
          "--video-max-frames", String(videoMaxFrames),
        ]
      : []),
    "--parser", parser,
    "--host", host,
    "--port", String(port),
  ];

  if (ssdCache.dir) {
    cliArgs.push("--ssd-cache-dir", ssdCache.dir);
    cliArgs.push("--ssd-cache-max-gb", String(ssdCache.maxGb));
  }
  if (moeTopK != null && Number.isSafeInteger(Number(moeTopK))) {
    cliArgs.push("--moe-top-k", String(moeTopK));
  }
  if (spec.draftModel) {
    cliArgs.push(arch === "muse_glimmer" ? "--speculative-draft-model" : "--draft-model", String(spec.draftModel));
  }
  if (spec.numSpecTokens != null) {
    cliArgs.push(arch === "muse_glimmer" ? "--num-speculative-tokens" : "--num-spec-tokens", String(spec.numSpecTokens));
  }
  if (visionDisabled) {
    cliArgs.push("--vision", "off");
  }
  if (options.mockEngine) {
    cliArgs.push("--mock-engine");
  }

  const env = {
    RUST_LOG: profile?.env?.RUST_LOG || "info",
    SM75_ENGINE_RUNTIME: "sm75-rt",
    SM75_PREFILL_CHUNK_12K: prefillChunk.flagVal,
    SM75_IMAGE_EMBED_CACHE_MB: String(imageEmbedCacheMb),
    SM75_MOE_PREFILL_ACCUM: "fp32",
    SM75_VISION: effectiveVisionMode === "0" ? "0" : effectiveVisionMode === "resident" ? "resident" : "ephemeral",
    ...(profile?.env?.CUDA_VISIBLE_DEVICES !== undefined
      ? { CUDA_VISIBLE_DEVICES: String(profile.env.CUDA_VISIBLE_DEVICES) }
      : {}),
  };
  if (profile?.env && typeof profile.env === "object") {
    for (const key of FORWARDED_PROFILE_ENV) {
      if (isForbiddenArEnvKey(key)) continue;
      if (Object.hasOwn(profile.env, key) && profile.env[key] !== undefined && profile.env[key] !== null && String(profile.env[key]) !== "") {
        env[key] = String(profile.env[key]);
      }
    }
  }
  // Enforce canonical env mappings (including disk -> mmap and Muse SWA-2048 lock).
  if (ssdCache.dir) {
    env.SM75_SSD_CACHE_DIR = ssdCache.dir;
  } else {
    delete env.SM75_SSD_CACHE_DIR;
  }
  if (pleRam.explicit || arch === "qwen4") {
    env.SM75_PLE_RAM_MODE = pleRam.envVal;
  }
  env.SM75_PREFILL_CHUNK_12K = prefillChunk.flagVal;
  env.SM75_IMAGE_EMBED_CACHE_MB = String(imageEmbedCacheMb);
  // Strictly lock MoE prefill accumulator to lossless fp32 default (never flip to lossy/unvalidated).
  env.SM75_MOE_PREFILL_ACCUM = "fp32";
  // Defense-in-depth strip against any forbidden lossy AR env keys.
  for (const key of Object.keys(env)) {
    if (isForbiddenArEnvKey(key)) delete env[key];
  }
  // Track I lossless 10K+ Prefill defaults for Qwen4 (strictly allowlisted, zero lossy AR compression vars).
  if (arch === "qwen4") {
    if (env.SM75_ENABLE_P2P_DMA === undefined) env.SM75_ENABLE_P2P_DMA = "auto";
    if (env.SM75_PREFILL_WS_MB === undefined) env.SM75_PREFILL_WS_MB = "auto";
  }
  if (arch === "muse_glimmer" && spec.method === "dflash2" && env.SM75_SPEC_ADAPTIVE === undefined) {
    env.SM75_SPEC_ADAPTIVE = spec.adaptive === false ? "0" : "1";
  }
  if (tp * dp >= 2 && env.NCCL_SOCKET_IFNAME === undefined) {
    env.NCCL_SOCKET_IFNAME = "=lo";
  }
  if (options.apiKey) {
    env.VLLM_API_KEY = String(options.apiKey);
  }

  return {
    engineRuntime: "sm75-rt",
    bin,
    args: cliArgs,
    env,
    displayCommand: [bin, ...cliArgs],
    metadata: {
      arch,
      parser,
      quant,
      denseQuant,
      lmHeadQuant,
      kvCacheDtype: kvDtype,
      specMethod: spec.method,
      numSpecTokens: spec.numSpecTokens,
      specAdaptive: arch === "muse_glimmer" && spec.method === "dflash2" ? spec.adaptive !== false : false,
      servedModelName: servedName,
      moeTopK: moeTopK != null ? Number(moeTopK) : null,
      watchYourNorms: arch === "qwen4" && moeTopK != null && Number(moeTopK) !== 8,
      visionMode: effectiveVisionMode,
      visionResidencyMode,
      visionEnabled: !visionDisabled,
      imageEmbedCacheMb,
      maxImagesPerPrompt: Number(maxImages),
      maxVideosPerPrompt: maxVideosNum,
      videoFps,
      videoMaxFrames,
      ssdCacheDir: ssdCache.dir,
      ssdCacheMaxGb: ssdCache.maxGb,
      pleRamMode: pleRam.mode,
      pleRamEnv: pleRam.envVal,
      prefillChunkMode: prefillChunk.mode,
      prefillChunk12k: prefillChunk.flagVal,
      moePrefillAccum: "fp32",
      tp,
      ep,
      dcp,
      dp,
    },
  };
}

/**
 * Compute `x-api-key-hash` header (`SHA-256(apiKey)` lowercase hex) for `/monitor/spec_decode`.
 */
export function apiKeyHashHeader(apiKey) {
  if (!apiKey) return {};
  return {
    "x-api-key-hash": crypto.createHash("sha256").update(String(apiKey)).digest("hex"),
  };
}

/**
 * Probe a running `sm75-rt` engine's `/health` and `/v1/models` endpoints.
 */
export async function probeEngineReady({
  port,
  apiKey = "",
  expectedModel = "",
  expectedRuntime = "sm75-rt",
  fetchImpl = globalThis.fetch,
  timeoutMs = 3000,
}) {
  const headers = apiKey ? { Authorization: `Bearer ${apiKey}` } : {};
  const healthRes = await fetchImpl(`http://127.0.0.1:${port}/health`, {
    headers,
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!healthRes.ok) {
    return { ok: false, reason: `health HTTP ${healthRes.status}` };
  }
  let healthJson = {};
  try {
    healthJson = await healthRes.json();
  } catch {
    return { ok: false, reason: "invalid /health JSON payload" };
  }
  const detectedRuntime = healthJson?.engine_runtime || "";
  if (expectedRuntime && detectedRuntime !== expectedRuntime) {
    return {
      ok: false,
      reason: `runtime mismatch: expected ${expectedRuntime}, got ${detectedRuntime || "unknown"}`,
    };
  }

  const modelsRes = await fetchImpl(`http://127.0.0.1:${port}/v1/models`, {
    headers,
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!modelsRes.ok) {
    return { ok: false, reason: `models HTTP ${modelsRes.status}` };
  }
  const payload = await modelsRes.json();
  const list = Array.isArray(payload?.data) ? payload.data : [];
  const matched = expectedModel
    ? list.find((m) => m.id === expectedModel) || list[0]
    : list[0];
  if (!matched) {
    return { ok: false, reason: "no model exposed by /v1/models" };
  }
  const maxModelLen = Number(matched.max_model_len);
  return {
    ok: true,
    engineRuntime: matched.engine_runtime || detectedRuntime || "sm75-rt",
    modelId: matched.id,
    maxModelLen: Number.isSafeInteger(maxModelLen) && maxModelLen > 0 ? maxModelLen : null,
  };
}

/**
 * Startup controller for `sm75-rt` (no Python fallback).
 */
export async function startSm75RtEngine(profile, hooks) {
  const {
    startSm75Rt,
    stopChild = async () => {},
    isAlive = () => true,
    fetchImpl = globalThis.fetch,
    sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
    now = Date.now,
    apiKey = "",
    sm75RtBin = process.env.SM75_RT_BIN || DEFAULT_SM75_RT_BIN,
    startupTimeoutMs = 120_000,
    pollIntervalMs = 1000,
    checkBinaryExists = (p) => fs.existsSync(p),
  } = hooks;

  if (!checkBinaryExists(sm75RtBin)) {
    throw new Error(`未找到 sm75-rt 二进制文件: ${sm75RtBin}`);
  }
  const plan = buildSm75RtLaunchPlan(profile, { bin: sm75RtBin, apiKey });
  const handle = await startSm75Rt(plan, profile);

  const port = Number(profile?.port ?? 8000);
  const deadline = now() + startupTimeoutMs;
  while (now() < deadline) {
    if (!isAlive(handle.child)) {
      await stopChild(handle.child).catch(() => {});
      throw new Error("sm75-rt 在就绪探针通过前异常退出");
    }
    try {
      const probe = await probeEngineReady({
        port,
        apiKey,
        expectedModel: plan.metadata.servedModelName,
        expectedRuntime: "sm75-rt",
        fetchImpl,
      });
      if (probe.ok) {
        return {
          ...handle,
          plan,
          probe,
          requestedRuntime: "sm75-rt",
          activeRuntime: "sm75-rt",
          fallbackUsed: false,
          fallbackReason: null,
        };
      }
    } catch {
      // Server still binding / loading weights.
    }
    await sleep(pollIntervalMs);
  }

  await stopChild(handle.child).catch(() => {});
  throw new Error(`sm75-rt 就绪探针超时 (${startupTimeoutMs}ms)`);
}

// Legacy symbol retained for import compatibility; SM75-RT never falls back to Python.
export const startDualEngineWithFallback = startSm75RtEngine;

/**
 * Attach normalized `engineRuntime` metadata to BenchLocal reports and Speedtest results.
 */
export function tagBenchmarkMetadata(record, runtimeInfo = {}) {
  const activeRuntime = "sm75-rt";
  const requestedRuntime = "sm75-rt";
  const engineMeta = {
    engineRuntime: activeRuntime,
    requestedRuntime,
    fallbackUsed: false,
    ...(runtimeInfo.denseQuant ? { denseQuant: String(runtimeInfo.denseQuant) } : {}),
    ...(runtimeInfo.lmHeadQuant ? { lmHeadQuant: String(runtimeInfo.lmHeadQuant) } : {}),
    ...(runtimeInfo.kvCacheDtype ? { kvCacheDtype: String(runtimeInfo.kvCacheDtype) } : {}),
    ...(runtimeInfo.specMethod ? { specMethod: String(runtimeInfo.specMethod) } : {}),
  };

  if (!record || typeof record !== "object") {
    return { engineRuntime: activeRuntime, runtimeMeta: engineMeta };
  }

  return {
    ...record,
    engineRuntime: activeRuntime,
    snapshot: {
      ...(record.snapshot && typeof record.snapshot === "object" ? record.snapshot : {}),
      engineRuntime: activeRuntime,
      runtimeMeta: engineMeta,
    },
  };
}
