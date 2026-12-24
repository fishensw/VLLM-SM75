// SPDX-License-Identifier: Apache-2.0
// VLLM-SM75-RT Pure-RT Ultra Engine Adapter (`sm75-rt`).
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
  "SM75_PLE_RAM_MODE",
]);

/**
 * Normalize and validate an engine runtime selector (Pure-RT Ultra supports `sm75-rt` only).
 */
export function normalizeEngineRuntime(value, fallback = DEFAULT_ENGINE_RUNTIME) {
  const raw = String(value ?? "").trim().toLowerCase();
  if (!raw) return fallback;
  if (raw === "sm75-rt" || raw === "sm75_rt" || raw === "rust" || raw === "rt") {
    return "sm75-rt";
  }
  throw new Error(`未知或不支持的推理引擎运行时: ${value} (Pure-RT Ultra 仅支持 sm75-rt)`);
}

/**
 * Resolve effective engine runtime for a profile (always `sm75-rt` in Pure-RT Ultra).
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

function resolveArch(profile, args) {
  const family = String(profile?.modelFamily || "").toLowerCase();
  if (family.includes("qwen3_5") || family.includes("qwen38")) return "qwen38";
  if (family.includes("qwen4")) return "qwen4";
  const modelPath = String(args[0] || profile?.name || "").toLowerCase();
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

function resolveKvDtype(profile, args, arch) {
  const env = profile?.env || {};
  const explicit = String(readArg(args, "--kv-cache-dtype", "")).toLowerCase();
  if (explicit.includes("nvfp4") || explicit.includes("fp4")) return "nvfp4";
  if (explicit.includes("fp8")) return "fp8";
  if (explicit === "fp16" || explicit === "half" || explicit === "float16") return "fp16";

  const layout = String(env.VLLM_KV_CACHE_LAYOUT || "").toLowerCase();
  if (layout.includes("nvfp4") || env.VLLM_SM75_QSA_NVFP4_MAIN_KV === "1") return "nvfp4";
  if (env.VLLM_SM75_QSA_FP8_MAIN_KV === "1" || layout.includes("fp8")) return "fp8";
  return arch === "qwen4" && resolveQuant(profile, args) === "nvfp4" ? "nvfp4" : "fp8";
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
  const cliVision = String(readArg(args, "--vision", "") ?? "").trim().toLowerCase();
  if (["off", "0", "false", "no"].includes(cliVision)) return true;
  if (["on", "1", "true", "yes"].includes(cliVision)) return false;
  if (profile?.disableVision === true || profile?.vision === "off" || profile?.vision === false) {
    return true;
  }
  const envRaw = String(profile?.env?.SM75_VISION ?? "").trim().toLowerCase();
  return ["0", "off", "false", "no"].includes(envRaw);
}

function resolveSpecConfig(args) {
  const directMethod = String(readArg(args, "--spec-method", "")).toLowerCase();
  if (directMethod) {
    const numSpecRaw = readArg(args, "--num-spec-tokens");
    const numSpec = numSpecRaw != null && Number.isSafeInteger(Number(numSpecRaw))
      ? Number(numSpecRaw)
      : null;
    const draftModel = readArg(args, "--draft-model");
    if (directMethod === "off" || directMethod === "none") {
      return { method: "off", draftModel: null, numSpecTokens: null };
    }
    if (directMethod === "mtp") {
      return { method: "mtp", draftModel: null, numSpecTokens: numSpec ?? 4 };
    }
    if (directMethod === "dflash" || directMethod === "dflash2") {
      return { method: "dflash2", draftModel: draftModel || null, numSpecTokens: numSpec ?? 7 };
    }
    if (directMethod === "dspark") {
      return { method: "dspark", draftModel: draftModel || null, numSpecTokens: numSpec ?? 7 };
    }
  }
  const spec = parseJsonSafe(readArg(args, "--speculative-config"));
  if (!spec || typeof spec !== "object") {
    return { method: "off", draftModel: null, numSpecTokens: null };
  }
  const rawMethod = String(spec.method || "").toLowerCase();
  const numSpec = Number.isSafeInteger(Number(spec.num_speculative_tokens))
    ? Number(spec.num_speculative_tokens)
    : null;
  if (rawMethod === "mtp" || rawMethod === "qwen3_5_mtp") {
    return { method: "mtp", draftModel: null, numSpecTokens: numSpec ?? 4 };
  }
  if (rawMethod === "dflash" || rawMethod === "dflash2") {
    return { method: "dflash2", draftModel: spec.model || null, numSpecTokens: numSpec ?? 7 };
  }
  if (rawMethod === "dspark") {
    return { method: "dspark", draftModel: spec.model || null, numSpecTokens: numSpec ?? 7 };
  }
  return { method: "off", draftModel: null, numSpecTokens: null };
}

/**
 * Validate Pure-RT profile constraints for `public/card-rules.mjs` / `card-store.mjs`.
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
    return "sm75-rt 内置原生 Tier-2 CPU KV 卸载，请关闭外部 LMCache 服务后再启用";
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
    readArg(args, "--served-model-name") || path.basename(modelPath) || "Qwen4-35B-A3B-NVFP4";

  const rawMaxLen = readArg(args, "--max-model-len", "-1");
  const maxModelLen = rawMaxLen === "auto" || rawMaxLen == null ? "-1" : String(rawMaxLen);
  const maxNumSeqs = readArg(args, "--max-num-seqs", "4");
  const rawMaxBatched = readArg(args, "--max-num-batched-tokens");
  const maxBatched = rawMaxBatched != null && rawMaxBatched !== ""
    ? String(rawMaxBatched)
    : (arch === "qwen4" ? "5120" : "4096");
  const longPrefillRaw = readArg(args, "--long-prefill-token-threshold");
  const longPrefill = longPrefillRaw != null && longPrefillRaw !== "" && Number.isFinite(Number(longPrefillRaw))
    ? String(Number(longPrefillRaw))
    : (Number(maxNumSeqs) <= 1 ? "0" : "1920");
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
    : (arch === "qwen4" ? (tp >= 8 ? 4 : tp >= 4 ? 2 : 1) : (tp >= 8 ? 4 : 1));
  const dp = Number(readArg(args, "--data-parallel-size", "1")) || 1;

  const directMoeTopK = readArg(args, "--moe-top-k");
  const hfOverrides = parseJsonSafe(readArg(args, "--hf-overrides"), {});
  const moeTopK =
    directMoeTopK ??
    hfOverrides?.num_experts_per_tok ??
    hfOverrides?.text_config?.num_experts_per_tok ??
    null;

  const spec = resolveSpecConfig(args);
  const visionDisabled = isVisionDisabled(profile, args);
  const directParser = String(readArg(args, "--parser", "")).toLowerCase();
  const toolParser = directParser || String(readArg(args, "--tool-call-parser", "")).toLowerCase();
  const parser = toolParser.includes("coder") ? "qwen3-coder" : "qwen4";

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
    "--max-num-batched-tokens", String(maxBatched),
    "--long-prefill-token-threshold", String(longPrefill),
    "--gpu-memory-utilization", String(gpuUtil),
    "--cpu-kv-offload-gib", String(cpuGiB),
    "--spec-method", spec.method,
    "--tp", String(tp),
    "--ep", String(ep),
    "--dcp", String(dcp),
    "--dp", String(dp),
    "--max-images-per-prompt", "8",
    "--parser", parser,
    "--host", host,
    "--port", String(port),
  ];

  if (moeTopK != null && Number.isSafeInteger(Number(moeTopK))) {
    cliArgs.push("--moe-top-k", String(moeTopK));
  }
  if (spec.draftModel) {
    cliArgs.push("--draft-model", String(spec.draftModel));
  }
  if (spec.numSpecTokens != null) {
    cliArgs.push("--num-spec-tokens", String(spec.numSpecTokens));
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
    ...(visionDisabled ? { SM75_VISION: "0" } : {}),
    ...(profile?.env?.CUDA_VISIBLE_DEVICES !== undefined
      ? { CUDA_VISIBLE_DEVICES: String(profile.env.CUDA_VISIBLE_DEVICES) }
      : {}),
  };
  if (profile?.env && typeof profile.env === "object") {
    for (const key of FORWARDED_PROFILE_ENV) {
      if (Object.hasOwn(profile.env, key) && profile.env[key] !== undefined && profile.env[key] !== null && String(profile.env[key]) !== "") {
        env[key] = String(profile.env[key]);
      }
    }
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
      quant,
      denseQuant,
      lmHeadQuant,
      kvCacheDtype: kvDtype,
      specMethod: spec.method,
      servedModelName: servedName,
      moeTopK: moeTopK != null ? Number(moeTopK) : null,
      watchYourNorms: arch === "qwen4" && moeTopK != null && Number(moeTopK) !== 8,
      visionEnabled: !visionDisabled,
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
 * Pure-RT startup controller for `sm75-rt` (no Python fallback).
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

// Legacy symbol retained for import compatibility; Pure-RT Ultra never falls back to Python.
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
