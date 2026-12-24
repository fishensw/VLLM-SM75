// SPDX-License-Identifier: Apache-2.0
// Shared by the browser and the workbench server. Keep this module free of
// Node imports and IO. The 14 packaged templates own paths and engine defaults.
export const ENGINE_RUNTIMES = Object.freeze(["sm75-rt"]);
export const DEFAULT_ENGINE_RUNTIME = "sm75-rt";
export const DENSE_QUANT_MODES = Object.freeze(["int8-group128", "w8a16", "fp16"]);
export const LM_HEAD_QUANT_MODES = Object.freeze(["w8a16", "fp16", "int8-group128"]);

export function normalizeEngineRuntime(value, fallback = DEFAULT_ENGINE_RUNTIME) {
  const raw = String(value ?? "").trim().toLowerCase();
  if (!raw) return fallback;
  if (raw === "sm75-rt" || raw === "sm75_rt" || raw === "rust" || raw === "rt") {
    return "sm75-rt";
  }
  throw Error(`未知或不支持的推理引擎运行时: ${value} (Pure-RT Ultra 仅支持 sm75-rt)`);
}

export function normalizeDenseQuant(value, fallback = "int8-group128") {
  const raw = String(value ?? "").trim().toLowerCase().replaceAll("_", "-");
  if (!raw) return fallback;
  if (raw === "int8") return "int8-group128";
  if (DENSE_QUANT_MODES.includes(raw)) return raw;
  throw Error(`未知 dense 量化模式: ${value} (仅支持 int8-group128、w8a16 或 fp16)`);
}

export function normalizeLmHeadQuant(value, fallback = "w8a16") {
  const raw = String(value ?? "").trim().toLowerCase().replaceAll("_", "-");
  if (!raw) return fallback;
  if (raw === "int8") return "int8-group128";
  if (LM_HEAD_QUANT_MODES.includes(raw)) return raw;
  throw Error(`未知 lm_head 量化模式: ${value} (仅支持 w8a16、fp16 或 int8-group128)`);
}

export function validateDualEngineProfile(profile, selection = {}) {
  try {
    normalizeEngineRuntime(selection.engineRuntime ?? profile?.engineRuntime);
  } catch (err) {
    return err.message;
  }

  const args = Array.isArray(profile?.args) ? profile.args : [];
  const weight = selection.weight ?? profile?.format ?? (/NVFP4/i.test(String(args[0] || "")) ? "nvfp4" : "fp8");
  if (!["fp8", "nvfp4"].includes(String(weight).toLowerCase())) {
    return "sm75-rt 仅支持 FP8 或 NVFP4 权重";
  }
  if (selection.cache === "lmcache" || profile?.lmcache?.enabled) {
    return "sm75-rt 内置原生 Tier-2 CPU KV 卸载，请关闭外部 LMCache 服务后再启用";
  }
  const tp = Number(selection.tp ?? arg(args, "--tensor-parallel-size", 4));
  if (![1, 2, 4, 8].includes(tp)) {
    return "sm75-rt 并行卡数（TP）须为 1、2、4 或 8";
  }
  const dp = Number(selection.dp ?? arg(args, "--data-parallel-size", 1));
  if (![1, 2, 4].includes(dp)) {
    return "sm75-rt 数据并行（DP）须为 1、2 或 4";
  }
  if (tp * dp > 8) {
    return "sm75-rt 并行总卡数（TP × DP）不能超过 8";
  }
  try {
    if (selection.denseQuant !== undefined) normalizeDenseQuant(selection.denseQuant);
    if (profile?.denseQuant !== undefined) normalizeDenseQuant(profile.denseQuant);
    if (selection.lmHeadQuant !== undefined) normalizeLmHeadQuant(selection.lmHeadQuant);
    if (profile?.lmHeadQuant !== undefined) normalizeLmHeadQuant(profile.lmHeadQuant);
  } catch (err) {
    return err.message;
  }
  return null;
}

export function formatSm75RtPreview(profile) {
  if (!profile || !Array.isArray(profile.args) || !profile.args[0]) return [];
  const a = profile.args;
  const modelPath = String(a[0]);
  const isQ4 = profile.modelFamily === "qwen4_exp" || /qwen4/i.test(modelPath);
  const arch = isQ4 ? "qwen4" : "qwen38";
  const quant = (profile.format || (/nvfp4/i.test(modelPath) ? "nvfp4" : "fp8")).toLowerCase();
  const denseQuant = normalizeDenseQuant(profile.denseQuant ?? profile.env?.SM75_DENSE_QUANT);
  const lmHeadQuant = normalizeLmHeadQuant(profile.lmHeadQuant ?? profile.env?.SM75_LM_HEAD_QUANT);
  const kv = String(arg(a, "--kv-cache-dtype", quant === "nvfp4" && isQ4 ? "nvfp4" : "fp8")).toLowerCase();
  const tp = Number(arg(a, "--tensor-parallel-size", 4)) || 4;
  const epExplicit = arg(a, "--expert-parallel-size") ?? arg(a, "--ep");
  const ep = epExplicit != null && epExplicit !== "" && Number.isFinite(Number(epExplicit))
    ? Math.max(1, Number(epExplicit))
    : (a.includes("--enable-expert-parallel") && isQ4 ? (tp >= 8 ? 4 : tp) : 1);
  const dcpExplicit = arg(a, "--decode-context-parallel-size");
  const dcp = dcpExplicit != null && dcpExplicit !== "" && Number.isFinite(Number(dcpExplicit))
    ? Math.max(1, Number(dcpExplicit))
    : (isQ4 ? (tp >= 8 ? 4 : tp >= 4 ? 2 : 1) : (tp >= 8 ? 4 : 1));
  const dp = Number(arg(a, "--data-parallel-size", 1)) || 1;
  const seqs = String(arg(a, "--max-num-seqs", 4));
  const batchRaw = arg(a, "--max-num-batched-tokens");
  const batch = batchRaw != null && batchRaw !== "" ? String(batchRaw) : String(isQ4 ? 5120 : 4096);
  const thresholdRaw = arg(a, "--long-prefill-token-threshold");
  const threshold = thresholdRaw != null && thresholdRaw !== "" && Number.isFinite(Number(thresholdRaw))
    ? String(Number(thresholdRaw))
    : String(Number(seqs) <= 1 ? 0 : 1920);
  const util = String(arg(a, "--gpu-memory-utilization", "0.91"));
  const maxLen = String(arg(a, "--max-model-len", "-1"));
  const cpuRaw = arg(a, "--cpu-kv-offload-gib") ?? arg(a, "--kv-offloading-size");
  const cpuGiB = cpuRaw != null && cpuRaw !== "" && Number.isFinite(Number(cpuRaw))
    ? String(Number(cpuRaw))
    : String(profile.cardEditor?.manual?.cache === "none" ? 0 : 16);
  const cliVision = String(arg(a, "--vision", "") ?? "").trim().toLowerCase();
  const envVision = String(profile?.env?.SM75_VISION ?? "").trim().toLowerCase();
  const visionDisabled = ["off", "0", "false", "no"].includes(cliVision)
    || (!["on", "1", "true", "yes"].includes(cliVision) && (profile?.disableVision === true || profile?.vision === "off" || profile?.vision === false || ["0", "off", "false", "no"].includes(envVision)));
  let spec = null;
  try { spec = JSON.parse(arg(a, "--speculative-config") || "null"); } catch {}
  const rawMethod = String(spec?.method || "off").toLowerCase();
  const specMethod = rawMethod === "qwen3_5_mtp" ? "mtp" : rawMethod === "dflash" ? "dflash2" : rawMethod;
  let hfOv = null;
  try { hfOv = JSON.parse(arg(a, "--hf-overrides") || "null"); } catch {}
  const moeTopK = hfOv?.text_config?.num_experts_per_tok ?? hfOv?.num_experts_per_tok ?? null;
  const servedName = arg(a, "--served-model-name") || modelPath.split("/").filter(Boolean).at(-1) || "Qwen4-35B-A3B-NVFP4";
  const toolParser = String(arg(a, "--parser", "") || arg(a, "--tool-call-parser", "")).toLowerCase();
  const parser = toolParser.includes("coder") ? "qwen3-coder" : "qwen4";
  const host = String(arg(a, "--host", "0.0.0.0"));
  const port = String(profile?.port ?? arg(a, "--port", "8000"));
  const out = [
    "/usr/local/bin/sm75-rt",
    "--model", modelPath,
    "--served-model-name", servedName,
    "--arch", arch,
    "--quant", quant,
    "--dense-quant", denseQuant,
    "--lm-head-quant", lmHeadQuant,
    "--kv-cache-dtype", kv,
    "--max-model-len", maxLen === "auto" ? "-1" : maxLen,
    "--max-num-seqs", seqs,
    "--max-num-batched-tokens", batch,
    "--long-prefill-token-threshold", threshold,
    "--gpu-memory-utilization", util,
    "--cpu-kv-offload-gib", cpuGiB,
    "--spec-method", specMethod,
    "--tp", String(tp),
    "--ep", String(ep),
    "--dcp", String(dcp),
    "--dp", String(dp),
    "--max-images-per-prompt", "8",
    "--parser", parser,
    "--host", host,
    "--port", port,
  ];
  if (moeTopK != null) out.push("--moe-top-k", String(moeTopK));
  if (spec?.model) out.push("--draft-model", String(spec.model));
  if (spec?.num_speculative_tokens != null) out.push("--num-spec-tokens", String(spec.num_speculative_tokens));
  if (visionDisabled) out.push("--vision", "off");
  return out;
}

const Q4 = "qwen4-35b-a3b";
const Q38 = "qwen38-27b";

function card(prefix, scene, weight, seqs) {
  const q4 = prefix === Q4;
  return Object.freeze({
    id: `${prefix}-${scene}`,
    name: `${q4 ? "Qwen4-35B-A3B" : "Qwen3.8-27B"} · ${scene === "long" ? "长上下文" : "多并发"}`,
    model: q4 ? "qwen4" : "qwen38", modelFamily: q4 ? "qwen4_exp" : "qwen3_5", scene,
    defaults: Object.freeze({weight, method: "dflash", kv: "auto", seqs}),
  });
}

export const CARDS = Object.freeze([
  card(Q4, "long", "nvfp4", 1), card(Q4, "multi", "fp8", 4),
  card(Q38, "long", "nvfp4", 1), card(Q38, "multi", "fp8", 2),
]);

const legacy = new Map();
for (const weight of ["fp8", "nvfp4"]) {
  for (const method of ["dflash2", "mtp4"]) {
    legacy.set(`${Q4}-${weight}-tp4-${method}-256k`, Q4 + "-multi");
    if (weight === "fp8") legacy.set(`${Q4}-fp8-tp4-${method}-131k`, Q4 + "-long");
  }
  for (const method of ["dflash2", "mtp", "dspark"]) {
    const size = weight === "fp8" && method === "dspark" ? "192k" : "256k";
    legacy.set(`${Q38}-${weight}-tp4-${method}-${size}`, Q38 + "-multi");
  }
}
const compressed = Q4 + "-nvfp4-tp4-dflash2-nvfp4kv-";
legacy.set(compressed + "long", Q4 + "-long");
legacy.set(compressed + "agent", Q4 + "-multi");
export const LEGACY_IDS = Object.freeze([...legacy.keys()]);

export function identify(profile) {
  const id = typeof profile === "string" ? profile : profile?.id;
  if (profile?.personal === true || profile?.kind === "personal") return null;
  return legacy.get(id) ?? CARDS.find(c => c.id === id)?.id ?? null;
}

function definition(id) {
  const c = CARDS.find(item => item.id === id);
  if (!c) throw Error("未知内置卡片");
  return c;
}

function tokenCount(value) {
  if (value === "auto" || value === "-1" || value === -1) return -1;
  const m = /^(\d+(?:\.\d+)?)([kKmMgG]?)$/.exec(String(value));
  if (!m) return NaN;
  if (!m[2]) return Number(m[1]);
  const factor = m[2] === m[2].toUpperCase() ? 1024 : 1000;
  return Number(m[1]) * factor ** ("kmg".indexOf(m[2].toLowerCase()) + 1);
}

// A scene selects defaults. The optimized four-way scheduler is independent
// of the card identity and must never be inherited by another model/method.
function fourWay(c, s) {
  return c.model === "qwen4" && s.method === "dflash" && s.seqs === 4;
}

function parseGpuList(raw) {
  if (typeof raw !== "string") return null;
  const parts = raw.split(",").map(s => s.trim()).filter(Boolean);
  if (!parts.length || !parts.every(p => /^\d+$/.test(p)) || new Set(parts).size !== parts.length) return null;
  return parts;
}

function defaultEpFor(q4, tp) {
  if (!q4) return 1;
  if (tp >= 8) return 4;
  if (tp === 4) return 4;
  if (tp === 2) return 2;
  return 1;
}

function defaultDcpFor(q4, tp) {
  if (q4) return tp >= 8 ? 4 : tp >= 4 ? 2 : 1;
  return tp >= 8 ? 4 : 1;
}

function parseEpValue(raw, q4, tp) {
  const defEp = defaultEpFor(q4, tp);
  if (raw === undefined || raw === null || raw === "") return defEp;
  if (raw === false || raw === "false" || raw === "no") return 1;
  if (raw === true || raw === "true" || raw === "yes") return q4 ? defEp : Math.max(2, tp);
  const n = Number(raw);
  return Number.isFinite(n) ? n : NaN;
}

function resolveVramTier(selection = {}) {
  let perGpuMiB = null;
  if (selection.totalMiB != null && Number.isFinite(Number(selection.totalMiB)) && Number(selection.totalMiB) > 0) {
    perGpuMiB = Number(selection.totalMiB);
  } else if (Array.isArray(selection.gpus) && selection.gpus.length) {
    const vals = selection.gpus.map(g => Number(g?.totalMiB)).filter(n => Number.isFinite(n) && n > 0);
    if (vals.length) perGpuMiB = Math.min(...vals);
  }
  if (perGpuMiB == null) return {tier: "16g", perGpuMiB: null};
  if (perGpuMiB <= 12288) return {tier: "11g", perGpuMiB};
  if (perGpuMiB <= 19456) return {tier: "16g", perGpuMiB};
  return {tier: "24g", perGpuMiB};
}

export function recommend(cardId, selection = {}) {
  const c = definition(cardId);
  const q4 = c.model === "qwen4";
  const weight = selection.weight ?? c.defaults.weight;
  const method = selection.method ?? c.defaults.method;
  const kv = selection.kv ?? "auto";
  const tp = Number(selection.tp ?? 4);
  const dp = Number(selection.dp ?? 1);
  const defaultSeqs = tp >= 8 && c.scene === "multi" ? (q4 ? 8 : 4) : c.defaults.seqs;
  const seqs = Number(selection.seqs ?? defaultSeqs);
  const nvWeight = q4 && weight === "nvfp4";
  const nvPreferred = nvWeight && tp >= 2 && selection.cache !== "lmcache";
  const resolvedKV = kv === "auto" ? (nvPreferred ? "nvfp4" : "fp8") : kv;
  const dcp = selection.dcp != null && selection.dcp !== "" ? Number(selection.dcp) : defaultDcpFor(q4, tp);
  const ep = parseEpValue(selection.ep, q4, tp);
  // -1 asks the engine to fit the actual block pool up to the model's limit
  // across all models, weights, speculative methods and concurrency counts.
  const context = -1;
  const draftTokens = method === "none" ? 0 : method === "mtp" ? (q4 ? 4 : 3) : 7;
  const baseBatch = tp >= 8
    ? (q4 ? (resolvedKV === "nvfp4" ? 10240 : 9216) : 8192)
    : (q4 ? 5120 : 4096);
  const baseThreshold = seqs <= 1
    ? 0
    : tp >= 8
      ? (q4 ? 2560 : 2048)
      : (q4 ? (seqs === 2 ? 2560 : 1920) : 2048);
  const {tier: vramTier} = resolveVramTier(selection);
  let batch = baseBatch;
  let threshold = baseThreshold;
  let gpuUtil = 0.91;
  let cpuGiB = 16;
  if (vramTier === "11g") {
    batch = Math.min(baseBatch, q4 ? 2560 : 2048);
    threshold = seqs <= 1 ? 0 : Math.min(baseThreshold, 1280);
    gpuUtil = 0.86;
    cpuGiB = 24;
  } else if (vramTier === "24g") {
    batch = tp >= 8 ? (q4 ? (resolvedKV === "nvfp4" ? 11520 : 10240) : 10240) : (q4 ? 6400 : 5120);
    threshold = seqs <= 1 ? 0 : (tp >= 8 ? (q4 ? 3200 : 2560) : 2560);
    gpuUtil = 0.93;
    cpuGiB = 8;
  }
  const denseQuant = normalizeDenseQuant(selection.denseQuant ?? "int8-group128");
  const lmHeadQuant = normalizeLmHeadQuant(selection.lmHeadQuant ?? "w8a16");
  return {weight, method, kv, tp, dp, dcp, ep, seqs, resolvedKV, context, draftTokens,
    batch, threshold, gpuUtil, vramTier, denseQuant, lmHeadQuant,
    cache: "native", cpuGiB, engineRuntime: "sm75-rt"};
}

export function conflict(cardId, selection = {}) {
  const c = definition(cardId);
  const q4 = c.model === "qwen4";
  try {
    if (selection.engineRuntime !== undefined) normalizeEngineRuntime(selection.engineRuntime);
    if (selection.denseQuant !== undefined) normalizeDenseQuant(selection.denseQuant);
    if (selection.lmHeadQuant !== undefined) normalizeLmHeadQuant(selection.lmHeadQuant);
  } catch (err) {
    return err.message;
  }
  const {weight, method, kv, tp, dp, dcp, ep, seqs, resolvedKV} = recommend(cardId, selection);
  if (!["fp8", "nvfp4"].includes(weight)) return "权重格式应为 FP8 或 NVFP4";
  if (!["none", "mtp", "dflash", "dspark"].includes(method)) return "未知推测解码方法";
  if (q4 && method === "dspark") return "Qwen4 暂无匹配的 DSpark 草稿";
  if (!["auto", "fp16", "fp8", "nvfp4"].includes(kv)) return "主 KV 仅支持自动、FP16、FP8 或 NVFP4";
  if (![1, 2, 4, 8].includes(tp)) return "并行卡数（TP）须为 1、2、4 或 8";
  if (![1, 2, 4].includes(dp)) return "数据并行（DP）须为 1、2 或 4";
  if (tp * dp > 8) return `TP(${tp}) × DP(${dp}) = ${tp * dp} 超过最大支持 8 卡`;
  const hostGpuCount = Number(selection.hostGpuCount);
  if (selection.hostGpuCount != null && Number.isFinite(hostGpuCount) && hostGpuCount > 0 && tp * dp > hostGpuCount) {
    return `TP(${tp}) × DP(${dp}) = ${tp * dp} 超过当前宿主可用 GPU 数（${hostGpuCount}）`;
  }
  if (!Number.isSafeInteger(dcp) || dcp < 1 || tp % dcp !== 0)
    return "DCP 须为正整数且能整除 TP";
  if (q4 && dcp > Math.max(1, tp / 2))
    return "Qwen4 不允许 TP1/TP2+DCP2 或 TP4+DCP4（DCP 须满足 dcp ≤ max(1, TP/2)）";
  const q38AllowedDcp = tp === 1 ? [1] : tp <= 4 ? [1, 2] : [1, 2, 4];
  if (!q4 && !q38AllowedDcp.includes(dcp))
    return "Qwen3.8 需要 DCP=1（TP2/4 可选 1 或 2，TP8 可选 1、2 或 4）";
  if (selection.cache === "lmcache")
    return "sm75-rt 内置原生 Tier-2 CPU KV 卸载，请关闭外部 LMCache 服务后再启用";
  if (!q4 && (selection.ep === true || selection.ep === "true" || selection.ep === "yes" || ep > 1))
    return "仅 Qwen4 MoE 模型支持专家并行（EP）";
  if (!Number.isSafeInteger(ep) || ![1, 2, 4, 8].includes(ep) || ep > tp || tp % ep !== 0) {
    return "专家并行（EP）须为 1、2、4 或 8，且不能超过 TP 并能整除 TP";
  }
  if (q4 && weight === "fp8" && tp >= 8 && ep === 1)
    return "Qwen4-FP8 在 TP8 下不支持 EP=1，请使用 EP=4 或 EP=8";
  if (q4 && tp === 8 && ep !== 4 && ep !== 8 && weight === "fp8")
    return "Qwen4-FP8 在 TP8 下须使用 EP=4 或 EP=8";
  if (!Number.isSafeInteger(seqs) || seqs < 1)
    return "并发数（seq）须为正整数";
  if (resolvedKV === "nvfp4" && !q4) return "Qwen3.8 仅支持 FP8 主 KV";
  if (resolvedKV === "nvfp4" && q4 && tp < 2) return "NVFP4 主 KV 至少需要 TP2";
  if (selection.draftTokens != null && method !== "none") {
    const dt = Number(selection.draftTokens);
    if (!Number.isSafeInteger(dt) || dt < 1) return "草稿数须为正整数";
  }
  if (selection.cache === "lmcache" && (method !== "none" || resolvedKV !== "fp8"))
    return "LMCache 需要关闭推测解码并选择 FP8 主 KV";
  if (selection.context != null && !q4 && tp <= 4) {
    const max = (!q4 && weight === "fp8" && method === "dspark") ? 196608 : 262144;
    const size = tokenCount(selection.context);
    if (size !== -1 && (size < 0 || size > max)) return `此 Qwen3.8 组合上下文上限为 ${max} tokens`;
  }
  return null;
}

// Only the managed options are singletons. Preserve the order, repeated
// occurrences and values of all unrelated options, including multi-value flags.
const aliases = new Map([
  ["-tp", "--tensor-parallel-size"], ["-pcp", "--prefill-context-parallel-size"],
  ["-dcp", "--decode-context-parallel-size"], ["-ep", "--expert-parallel-size"],
  ["-dp", "--data-parallel-size"], ["-pp", "--pipeline-parallel-size"],
  ["-q", "--quantization"],
]);
function locate(args, key) {
  let found = null;
  for (let i = 1; i < args.length; i++) {
    const token = args[i];
    const eq = token.indexOf("=");
    const flag = (eq === -1 ? token : token.slice(0, eq)).replaceAll("_", "-");
    if ((aliases.get(flag) ?? flag) !== key) continue;
    if (found) throw Error(`${key} 参数重复`);
    const value = eq === -1 ? args[i + 1] : token.slice(eq + 1);
    if (!value || /^--?[a-z]/i.test(value)) throw Error(`${key} 缺少参数值`);
    found = {index: i, count: eq === -1 ? 2 : 1, value};
  }
  return found;
}
const arg = (args, key, fallback = null) => locate(args, key)?.value ?? fallback;
function put(args, key, value) {
  const old = locate(args, key);
  if (old && old.value === String(value)) return;
  const replacement = value == null ? [] : [key, String(value)];
  args.splice(old?.index ?? args.length, old?.count ?? 0, ...replacement);
}
function parseObject(value, key) {
  if (value == null) return null;
  try {
    const obj = JSON.parse(value);
    if (obj && typeof obj === "object" && !Array.isArray(obj)) return obj;
  } catch {}
  throw Error(`${key} 需要合法 JSON 对象`);
}

export function selectionOf(profile) {
  const a = profile.args;
  const spec = parseObject(arg(a, "--speculative-config"), "--speculative-config");
  const method = !spec ? "none" : spec.method === "qwen3_5_mtp" ? "mtp" : spec.method;
  const weight = profile.format ?? (/NVFP4/i.test(a[0] === "${MODEL}" ? profile.defaultModel : a[0]) ? "nvfp4" : "fp8");
  const transfer = arg(a, "--kv-transfer-config");
  const backend = arg(a, "--kv-offloading-backend");
  const size = arg(a, "--kv-offloading-size");
  const explicitZeroOffload = size != null && size !== "" && Number(size) === 0 && !backend;
  const cache = profile.lmcache?.enabled === true ? "lmcache"
    : transfer || (backend && backend !== "native") ? "custom"
    : explicitZeroOffload ? "none"
    : size != null || backend ? "native" : "none";
  const kv = arg(a, "--kv-cache-dtype", "auto");
  const tp = Number(arg(a, "--tensor-parallel-size", 4));
  const dp = Number(arg(a, "--data-parallel-size", 1));
  const q4 = profile.modelFamily === "qwen4_exp" || /qwen4/i.test(String(a[0] === "${MODEL}" ? (profile.defaultModel || "") : a[0]));
  const epRaw = arg(a, "--expert-parallel-size");
  const ep = epRaw != null && epRaw !== "" && Number.isFinite(Number(epRaw))
    ? Number(epRaw)
    : a.includes("--enable-expert-parallel") ? defaultEpFor(q4, tp) : 1;
  const dcpRaw = arg(a, "--decode-context-parallel-size");
  const dcp = dcpRaw != null && dcpRaw !== "" && Number.isFinite(Number(dcpRaw))
    ? Number(dcpRaw)
    : defaultDcpFor(q4, tp);
  return {weight, method, kv: kv === "fp8_e4m3" ? "fp8" : kv,
    tp, dp, ep, dcp,
    seqs: Number(arg(a, "--max-num-seqs")), context: tokenCount(arg(a, "--max-model-len")),
    batch: Number(arg(a, "--max-num-batched-tokens")),
    threshold: Number(arg(a, "--long-prefill-token-threshold", 0)),
    draftTokens: Number(spec?.num_speculative_tokens ?? 0),
    draftModel: spec?.model === "${DRAFT_MODEL}" ? profile.defaultDraftModel : spec?.model,
    cache, cpuGiB: size == null ? null : Number(size),
    denseQuant: normalizeDenseQuant(profile?.denseQuant ?? profile?.env?.SM75_DENSE_QUANT),
    lmHeadQuant: normalizeLmHeadQuant(profile?.lmHeadQuant ?? profile?.env?.SM75_LM_HEAD_QUANT),
    engineRuntime: normalizeEngineRuntime(profile?.engineRuntime)};
}

function sourceId(c, r) {
  const method = r.method === "mtp" ? (c.model === "qwen4" ? "mtp4" : "mtp")
    : r.method === "dspark" ? "dspark" : "dflash2";
  if (c.model === "qwen38") {
    const size = r.weight === "fp8" && method === "dspark" ? "192k" : "256k";
    return `${Q38}-${r.weight}-tp4-${method}-${size}`;
  }
  if (r.weight === "nvfp4" && r.method === "dflash" &&
      (r.resolvedKV === "nvfp4" || fourWay(c, r)))
    return compressed + (r.seqs === 1 ? "long" : "agent");
  const size = r.weight === "fp8" && r.seqs === 1 ? "131k" : "256k";
  return `${Q4}-${r.weight}-tp4-${method}-${size}`;
}

function fitFP8(c, s) {
  return c.model === "qwen4" && s.seqs > 1 && s.kv === "fp8" && s.context === -1;
}

export function resolveCard(templates, cardId, selection = {}) {
  const c = definition(cardId);
  const reason = conflict(cardId, selection);
  if (reason) throw Error(reason);
  const r = recommend(cardId, selection);
  const id = sourceId(c, r);
  const sources = templates.filter(t => t.id === id);
  if (sources.length !== 1) throw Error(`内置基础模板丢失或重复 ${id}`);
  const profile = structuredClone(sources[0]);
  Object.assign(profile, {id: c.id, name: c.name, format: r.weight, modelFamily: c.modelFamily});
  const a = profile.args;
  if (a[0] === "${MODEL}") a[0] = profile.defaultModel;
  if (!a[0]) throw Error("基础模板缺少模型路径");
  const context = tokenCount(selection.context ?? r.context);
  const batch = Number(selection.batch ?? r.batch);
  const threshold = Number(selection.threshold ?? r.threshold);
  const dcp = Number(selection.dcp ?? r.dcp);
  put(a, "--tensor-parallel-size", r.tp);
  if (r.dp > 1 || locate(a, "--data-parallel-size")) {
    put(a, "--data-parallel-size", r.dp);
  }
  if (r.ep > 1) {
    for (let i = a.length - 1; i >= 1; i--) {
      if (a[i] === "--no-enable-expert-parallel") a.splice(i, 1);
    }
    if (!a.includes("--enable-expert-parallel")) {
      const hcIdx = a.indexOf("--enable-hc-sp");
      if (hcIdx >= 0) a.splice(hcIdx + 1, 0, "--enable-expert-parallel");
      else a.push("--enable-expert-parallel");
    }
    put(a, "--expert-parallel-size", r.ep);
  } else {
    for (let i = a.length - 1; i >= 1; i--) {
      if (a[i] === "--enable-expert-parallel" || a[i] === "--no-enable-expert-parallel") a.splice(i, 1);
    }
    if (c.model === "qwen4" || locate(a, "--expert-parallel-size")) {
      put(a, "--expert-parallel-size", 1);
    }
  }
  put(a, "--kv-cache-dtype", r.resolvedKV);
  put(a, "--decode-context-parallel-size", dcp);
  put(a, "--prefill-context-parallel-size", 1);
  if (r.resolvedKV === "nvfp4" && ![null, "[]"].includes(arg(a, "--kv-cache-dtype-skip-layers")))
    put(a, "--kv-cache-dtype-skip-layers", null);
  put(a, "--max-num-seqs", r.seqs);
  put(a, "--max-model-len", context);
  put(a, "--max-num-batched-tokens", batch);
  put(a, "--long-prefill-token-threshold", threshold);
  if (selection.gpuUtil != null || selection.totalMiB != null || (Array.isArray(selection.gpus) && selection.gpus.length)) {
    put(a, "--gpu-memory-utilization", String(selection.gpuUtil ?? r.gpuUtil));
  }

  const env = profile.env ??= {};
  delete env.VLLM_SM75_QSA_FLASHINFER_PREFILL;
  env.VLLM_SM75_PROFILE = "auto";
  const worldSize = r.tp * r.dp;
  const userGpus = parseGpuList(selection.cudaVisibleDevices ?? selection.gpuIds);
  const gpuIds = userGpus && userGpus.length === worldSize
    ? userGpus.join(",")
    : Array.from({length: worldSize}, (_, i) => String(i)).join(",");
  env.CUDA_VISIBLE_DEVICES = gpuIds;
  if (profile.power) profile.power.gpus = gpuIds;
  if (worldSize >= 2) {
    env.NCCL_P2P_LEVEL = "SYS";
    env.NCCL_IB_DISABLE = "1";
    env.GLOO_SOCKET_IFNAME = "lo";
    env.NCCL_SOCKET_IFNAME = "=lo";
    env.VLLM_ALLREDUCE_USE_FLASHINFER = "0";
    env.VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC = "1";
    env.VLLM_ALLREDUCE_USE_SYMM_MEM = "0";
    env.VLLM_USE_NCCL_SYMM_MEM = "0";
  }
  for (const key of ["SM75_FP8_WINDOWS", "SM75_FOUR_WAY_PREFILL", "SM75_FIT_FP8_PER_SEQ"])
    delete env[key];
  if (fourWay(c, r)) {
    env.SM75_FP8_WINDOWS = "1";
    env.SM75_FOUR_WAY_PREFILL = "1";
    if (r.weight === "nvfp4") env.VLLM_GPU_SYNC_CHECK = "error";
  }
  if (fitFP8(c, {...r, kv: r.resolvedKV, context})) env.SM75_FIT_FP8_PER_SEQ = "1";

  if (r.method === "none") {
    put(a, "--speculative-config", null);
    delete profile.defaultDraftModel;
  } else {
    const spec = parseObject(arg(a, "--speculative-config"), "--speculative-config");
    if (!spec) throw Error("基础模板缺少推测解码参数");
    spec.num_speculative_tokens = Number(selection.draftTokens ?? r.draftTokens);
    if (r.method !== "mtp") {
      const file = spec.model === "${DRAFT_MODEL}" ? profile.defaultDraftModel : spec.model;
      spec.model = selection.draftModel ?? file;
      if (Object.hasOwn(profile, "defaultDraftModel")) profile.defaultDraftModel = spec.model;
    } else {
      delete profile.defaultDraftModel;
    }
    put(a, "--speculative-config", JSON.stringify(spec));
  }

  const cache = selection.cache ?? "native";
  if (!["native", "none", "lmcache", "custom"].includes(cache)) throw Error("未知缓存后端");
  if (cache === "native") {
    put(a, "--kv-offloading-backend", "native");
    put(a, "--kv-offloading-size", selection.cpuGiB ?? r.cpuGiB);
  } else if (cache === "none") {
    put(a, "--kv-offloading-backend", null);
    put(a, "--kv-offloading-size", 0);
  } else {
    put(a, "--kv-offloading-backend", null);
    put(a, "--kv-offloading-size", null);
    if (cache === "lmcache") {
      if (!selection.lmcache) throw Error("请先填写 LMCache 配置");
      profile.lmcache = {...structuredClone(selection.lmcache), enabled: true};
    }
    if (cache === "custom") {
      const transfer = selection.transferConfig;
      if (!transfer) throw Error("请保留自定义连接器配置");
      put(a, "--kv-transfer-config", typeof transfer === "string" ? transfer : JSON.stringify(transfer));
    }
  }
  profile.engineRuntime = normalizeEngineRuntime(selection.engineRuntime ?? DEFAULT_ENGINE_RUNTIME);
  if (selection.denseQuant !== undefined) {
    const dq = normalizeDenseQuant(selection.denseQuant);
    if (dq !== "int8-group128") profile.denseQuant = dq;
    else delete profile.denseQuant;
  }
  if (selection.lmHeadQuant !== undefined) {
    const lhq = normalizeLmHeadQuant(selection.lmHeadQuant);
    if (lhq !== "w8a16") profile.lmHeadQuant = lhq;
    else delete profile.lmHeadQuant;
  }
  return validateCard(profile);
}

export function validateCard(profile, options = {}) {
  if (profile?.engineRuntime !== undefined) {
    const rtReason = validateDualEngineProfile(profile);
    if (rtReason) throw Error(rtReason);
  }
  const cardId = identify(profile);
  if (!cardId) return profile;
  const c = definition(cardId);
  const a = profile.args;
  if (!Array.isArray(a) || !a[0] || !a.every(x => typeof x === "string" && !x.includes("\0")))
    throw Error("卡片缺少完整的模型参数");
  const s = selectionOf(profile);
  const reason = conflict(cardId, options?.hostGpuCount != null ? {...s, hostGpuCount: options.hostGpuCount} : s);
  if (reason) throw Error(reason);
  const dualReason = validateDualEngineProfile(profile, s);
  if (dualReason) throw Error(dualReason);
  const q4 = c.model === "qwen4";
  if (profile.modelFamily && profile.modelFamily !== c.modelFamily)
    throw Error("卡片与模型家族不一致");
  // Respect custom mount points. Only reject names which unambiguously
  // identify one of the other packaged checkpoints.
  const path = a[0] === "${MODEL}" ? profile.defaultModel : a[0];
  const modelName = /(?:^|\/)(Qwen4-35B-A3B|Qwen3\.8-27B)-(FP8|NVFP4)\/?$/i.exec(path);
  if (modelName && (q4 !== /^qwen4/i.test(modelName[1]) || modelName[2].toLowerCase() !== s.weight))
    throw Error("模型路径与卡片的模型或权重格式不一致");
  if (s.kv === "auto") throw Error("自动 KV 必须在启动前解析为实际精度");
  const tp = Number(arg(a, "--tensor-parallel-size", 1));
  const dp = Number(arg(a, "--data-parallel-size", 1));
  const pcp = Number(arg(a, "--prefill-context-parallel-size", 1));
  const dcp = Number(arg(a, "--decode-context-parallel-size", 1));
  const pp = Number(arg(a, "--pipeline-parallel-size", 1));
  const util = Number(arg(a, "--gpu-memory-utilization", 0.91));
  if (![tp, dp, pcp, dcp, pp].every(n => Number.isSafeInteger(n) && n > 0) ||
      tp % dcp || tp * dp * pp * pcp > 8)
    throw Error("并行设置超出八卡范围或 DCP 不能整除 TP");
  if (options?.hostGpuCount > 0 && tp * dp > options.hostGpuCount)
    throw Error(`TP(${tp}) × DP(${dp}) = ${tp * dp} 超过当前宿主可用 GPU 数（${options.hostGpuCount}）`);
  const q38AllowedDcp = tp === 1 ? [1] : tp <= 4 ? [1, 2] : [1, 2, 4];
  if (pcp !== 1 || (!q4 && !q38AllowedDcp.includes(dcp)) || (q4 && dcp > Math.max(1, tp / 2)))
    throw Error(q4 ? "Qwen4 不允许 TP1/TP2+DCP2 或 TP4+DCP4（DCP 须满足 dcp ≤ max(1, TP/2)）" : "Qwen3.8 需要 PCP1（TP1 须 DCP=1，TP2/4 可选 1 或 2，TP8 可选 1、2 或 4）");
  if (q4 && s.weight === "fp8" && tp >= 8 && s.ep === 1)
    throw Error("Qwen4-FP8 在 TP8 下不支持 EP=1，请使用 EP=4 或 EP=8");
  if (!q4 && (s.ep > 1 || a.includes("--enable-expert-parallel")))
    throw Error("Qwen3.8 为稠密模型，不支持专家并行（EP > 1）");
  if (tp >= 8 && String(profile.env?.NCCL_P2P_LEVEL || "").toUpperCase() === "PIX")
    throw Error("8 卡下禁止设置 NCCL_P2P_LEVEL=PIX（大包劣化 3.9×），请改为 SYS");
  if (!(util > 0 && util <= 1)) throw Error("显存利用率应大于 0 且不超过 1");
  if (!Number.isSafeInteger(s.batch) || s.batch < s.seqs || !Number.isSafeInteger(s.threshold)
      || s.threshold < 0 || s.threshold > s.batch)
    throw Error("批预算须覆盖并发数，长预填充阈值应在 0 和批预算之间");
  if (s.context !== -1 && (!Number.isSafeInteger(s.context) || s.context <= 0 || (q4 && s.context > 1048576)))
    throw Error("上下文长度无效或超出模型上限");
  const env = profile.env || {};
  const layout = q4 ? "BLNHC" : "LBNHC";
  if (env.VLLM_KV_CACHE_LAYOUT && env.VLLM_KV_CACHE_LAYOUT !== layout)
    throw Error(`该模型需要 ${layout} 缓存布局`);
  const quant = arg(a, "--quantization");
  if (quant && ((s.weight === "nvfp4" && quant === "fp8") || (s.weight === "fp8" && quant !== "fp8")))
    throw Error("权重格式与量化加载器不一致");
  const spec = parseObject(arg(a, "--speculative-config"), "--speculative-config");
  if (spec) {
    if (!["mtp", "dflash", "dspark"].includes(s.method))
      throw Error("关闭推测解码时请移除 --speculative-config");
    if (!Number.isSafeInteger(s.draftTokens) || s.draftTokens < 1)
      throw Error("草稿数需要正整数");
    if (s.method === "mtp") {
      if (spec.method !== (q4 ? "mtp" : "qwen3_5_mtp") ||
          ["model", "attention_backend", "draft_sample_method", "kv_cache_dtype"].some(k => Object.hasOwn(spec, k)))
        throw Error("内置 MTP 方法与模型不匹配或残留外部草稿参数");
    } else {
      if (spec.method !== s.method || typeof s.draftModel !== "string" || !s.draftModel.trim())
        throw Error("外部推测解码需要草稿模型路径");
      const draft = /(?:^|\/)(Qwen4-35B-A3B|Qwen3\.8-27B)-(DFlash2|DSpark)\/?$/i.exec(s.draftModel);
      if (draft && (q4 !== /^qwen4/i.test(draft[1]) || (s.method === "dflash") !== /^dflash/i.test(draft[2])))
        throw Error("草稿路径与模型家族或推测解码方法不一致");
      if (spec.kv_cache_dtype !== "float16" || spec.attention_backend !== "TRITON_ATTN"
          || spec.draft_sample_method !== (s.method === "dspark" ? "probabilistic" : "greedy"))
        throw Error("草稿需使用 FP16 KV、TRITON_ATTN 和对应方法的采样方式");
    }
  }
  if (!fourWay(c, s) && (env.SM75_FOUR_WAY_PREFILL === "1" || env.SM75_FP8_WINDOWS === "1"))
    throw Error("四路预填充开关与当前模型、解码方式或并发数不匹配");
  const validSm75Dcp = ((tp === 4 && dcp === 2) || (tp === 8 && (dcp === 4 || dcp === 2)))
    && pcp === 1 && pp === 1 && ["half", "float16"].includes(arg(a, "--dtype"));
  const validNvfp4Kv = q4 && tp >= 2 && dcp <= Math.max(1, tp / 2)
    && pcp === 1 && pp === 1 && ["half", "float16"].includes(arg(a, "--dtype"));
  if (s.kv === "nvfp4") {
    if (!validNvfp4Kv)
      throw Error("NVFP4 主 KV 需要 Qwen4 TP2/DCP1、TP4/DCP≤2 或 TP8/DCP≤4、PCP1、PP1 和 FP16");
    if (![null, "[]"].includes(arg(a, "--kv-cache-dtype-skip-layers")))
      throw Error("NVFP4 主 KV 不能跳过 QSA 层");
  }
  if (fourWay(c, s)) {
    if (!validSm75Dcp)
      throw Error("多路预填充优化需要 TP4/DCP2 或 TP8/DCP4(或 DCP2)、PCP1、PP1 和 FP16");
  }
  if (q4) {
    const attention = parseObject(arg(a, "--attention-config"), "--attention-config");
    const dotted = arg(a, "--attention-config.indexer-kv-dtype");
    if (dotted && attention?.indexer_kv_dtype != null) throw Error("Indexer KV 参数重复");
    if (!["auto", "fp16"].includes(dotted ?? attention?.indexer_kv_dtype ?? "auto"))
      throw Error("SM75 的 Qwen4 Indexer KV 仅支持 FP16");
  }
  if (fitFP8(c, s) !== (env.SM75_FIT_FP8_PER_SEQ === "1"))
    throw Error("FP8 独立拟合开关与权重、并发或上下文不一致");

  const transfer = parseObject(arg(a, "--kv-transfer-config"), "--kv-transfer-config");
  const backend = arg(a, "--kv-offloading-backend");
  const sizeVal = arg(a, "--kv-offloading-size");
  const nativeArgs = backend || (sizeVal != null && Number(sizeVal) > 0);
  if (transfer && (backend || sizeVal != null)) throw Error("自定义连接器与原生 CPU KV 不能同时使用");
  if (s.cache === "native" && !(Number.isFinite(s.cpuGiB) && s.cpuGiB > 0))
    throw Error("原生 CPU KV 容量必须大于 0");
  if (profile.lmcache?.enabled && (transfer || nativeArgs))
    throw Error("LMCache 与原生 CPU KV 或自定义连接器互斥");
  if (String(transfer?.kv_connector ?? "").toLowerCase().includes("lmcache")
      && (s.method !== "none" || s.kv !== "fp8"))
    throw Error("LMCache 需要关闭推测解码并选择 FP8 主 KV");
  return profile;
}

export const SM75_OPTIMIZATION_SUMMARY = Object.freeze([
  "Pure-Rust sm75-rt",
  "Humming AOT FP8/NVFP4",
  "INT8 Group128 Dense",
  "W8A16 LM Head",
  "GDN-TC Tensor Core",
  "QSA WMMA Prefill+Decode",
  "Direct DCP",
  "Prefill HC-SP",
  "Watch Your Norms",
  "Tier-2 CPU KV",
]);

/**
 * Ensure EVERY profile (built-in card, personal template, model-library draft,
 * or imported JSON) receives the complete SM75 optimization baseline unless the
 * user explicitly opted out of a specific feature.
 */
export function ensureSm75Optimizations(input, {upgradeDefaults = false} = {}) {
  if (!input || !Array.isArray(input.args) || !input.args.length) return input;
  const profile = structuredClone(input);
  profile.engineRuntime = "sm75-rt";
  const a = profile.args;
  const env = profile.env ??= {};
  const modelPath = String(a[0] === "${MODEL}" ? (profile.defaultModel || "") : a[0]);
  const isQwen4 = profile.modelFamily === "qwen4_exp" || /qwen4/i.test(modelPath);
  const isQwen38 = profile.modelFamily === "qwen3_5" || /qwen3[._]?[58]/i.test(modelPath);
  const tp = Math.max(1, Number(arg(a, "--tensor-parallel-size", "4")) || 4);
  const dp = Math.max(1, Number(arg(a, "--data-parallel-size", "1")) || 1);
  const manual = profile.cardEditor?.manual || {};

  // 1. Unified SM75 engine profile & multi-GPU PCIe-IPC / NCCL defaults
  if (!env.VLLM_SM75_PROFILE) env.VLLM_SM75_PROFILE = "auto";
  if (env.VLLM_SM75_PROFILE === "auto") delete env.VLLM_SM75_QSA_FLASHINFER_PREFILL;
  if (env.VLLM_USE_FLASHINFER_SAMPLER === undefined) env.VLLM_USE_FLASHINFER_SAMPLER = "0";
  if (env.VLLM_WORKER_MULTIPROC_METHOD === undefined) env.VLLM_WORKER_MULTIPROC_METHOD = "spawn";
  if (tp * dp >= 2) {
    if (env.VLLM_ALLREDUCE_USE_FLASHINFER === undefined) env.VLLM_ALLREDUCE_USE_FLASHINFER = "0";
    if (env.VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC === undefined) env.VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC = "1";
    if (env.VLLM_ALLREDUCE_USE_SYMM_MEM === undefined) env.VLLM_ALLREDUCE_USE_SYMM_MEM = "0";
    if (env.VLLM_USE_NCCL_SYMM_MEM === undefined) env.VLLM_USE_NCCL_SYMM_MEM = "0";
    if (!env.NCCL_P2P_LEVEL || (tp >= 8 && String(env.NCCL_P2P_LEVEL).toUpperCase() === "PIX")) {
      env.NCCL_P2P_LEVEL = "SYS";
    }
    if (env.NCCL_IB_DISABLE === undefined) env.NCCL_IB_DISABLE = "1";
    if (env.GLOO_SOCKET_IFNAME === undefined) env.GLOO_SOCKET_IFNAME = "lo";
    if (!env.NCCL_SOCKET_IFNAME) env.NCCL_SOCKET_IFNAME = "=lo";
  }
  if (isQwen4 && !env.VLLM_KV_CACHE_LAYOUT) env.VLLM_KV_CACHE_LAYOUT = "BLNHC";
  if (isQwen38 && !env.VLLM_KV_CACHE_LAYOUT) env.VLLM_KV_CACHE_LAYOUT = "LBNHC";

  // 2. Hybrid GDN models (Qwen4 & Qwen3.8): activate sm75_gdn_tc via triton backend
  let smOv = {};
  try { smOv = JSON.parse(env.VLLM_SM75_OVERRIDES || "{}"); } catch {}
  if ((isQwen4 || isQwen38) && smOv.gdn_tc !== false) {
    let add = {};
    try { add = parseObject(arg(a, "--additional-config"), "--additional-config") || {}; } catch { add = {}; }
    if (!add.gdn_prefill_backend || add.gdn_prefill_backend === "flashqla_legacy") {
      add.gdn_prefill_backend = "triton";
      put(a, "--additional-config", JSON.stringify(add));
    }
  }

  // 3. Qwen4 MoE specific defaults: HC-SP, DCP (TP1/2->1, TP4->2, TP8->4), EP (TP1->1, TP2->2, TP4->4, TP8->4)
  if (isQwen4) {
    if (!a.includes("--enable-hc-sp") && !a.includes("--no-enable-hc-sp")) {
      a.push("--enable-hc-sp");
    }
    if (!arg(a, "--decode-context-parallel-size")) {
      put(a, "--decode-context-parallel-size", defaultDcpFor(true, tp));
      if (!arg(a, "--prefill-context-parallel-size")) put(a, "--prefill-context-parallel-size", 1);
    }
    if (upgradeDefaults && tp >= 2 && !arg(a, "--expert-parallel-size") && !a.includes("--enable-expert-parallel") && !a.includes("--no-enable-expert-parallel")) {
      if (manual.ep !== false && manual.ep !== 1) {
        const defEp = defaultEpFor(true, tp);
        const hcIdx = a.indexOf("--enable-hc-sp");
        if (hcIdx >= 0) a.splice(hcIdx + 1, 0, "--enable-expert-parallel");
        else a.push("--enable-expert-parallel");
        put(a, "--expert-parallel-size", defEp);
      }
    }
  } else if (isQwen38 && !arg(a, "--decode-context-parallel-size")) {
    put(a, "--decode-context-parallel-size", defaultDcpFor(false, tp));
    if (!arg(a, "--prefill-context-parallel-size")) put(a, "--prefill-context-parallel-size", 1);
  }

  // 3b. Optimal SM75 batching, long-prefill threshold & GPU utilization defaults
  if (isQwen4 || isQwen38) {
    const seqs = Math.max(1, Number(arg(a, "--max-num-seqs", "1")) || 1);
    const kv = String(arg(a, "--kv-cache-dtype", "fp8")).toLowerCase();
    const optBatch = tp >= 8
      ? (isQwen4 ? (kv === "nvfp4" ? 10240 : 9216) : 8192)
      : (isQwen4 ? 5120 : 4096);
    const optThreshold = seqs <= 1
      ? 0
      : tp >= 8
        ? (isQwen4 ? 2560 : 2048)
        : (isQwen4 ? (seqs === 2 ? 2560 : 1920) : 2048);
    const curBatch = Number(arg(a, "--max-num-batched-tokens", "0")) || 0;
    const hasExplicitThreshold = locate(a, "--long-prefill-token-threshold") !== null;
    const curThreshold = hasExplicitThreshold ? Number(arg(a, "--long-prefill-token-threshold", "0")) : null;
    if (!curBatch || (upgradeDefaults && [4096, 5120, 5376, 8192, 9216, 10240].includes(curBatch))) {
      put(a, "--max-num-batched-tokens", optBatch);
    }
    if (!hasExplicitThreshold) {
      put(a, "--long-prefill-token-threshold", optThreshold);
    } else if (upgradeDefaults && curThreshold !== 0 && [1280, 1920, 2048, 2560].includes(curThreshold)) {
      put(a, "--long-prefill-token-threshold", optThreshold);
    }
    if (!arg(a, "--gpu-memory-utilization")) {
      put(a, "--gpu-memory-utilization", "0.91");
    }
  }

  // 4. CUDA Graph FULL_DECODE_ONLY default
  if (!arg(a, "--compilation-config")) {
    put(a, "--compilation-config", JSON.stringify({mode: 0, cudagraph_mode: "FULL_DECODE_ONLY"}));
  }

  // 5. Prefix caching + shared checkpoint + GDS + Leaf-Last defaults (unless explicitly disabled)
  if (!a.includes("--no-enable-prefix-caching")) {
    if (!a.includes("--enable-prefix-caching")) a.push("--enable-prefix-caching");
    if ((isQwen4 || isQwen38) && manual.checkpoint !== false && !a.includes("--enable-mamba-shared-prefix-checkpoint")) {
      a.push("--enable-mamba-shared-prefix-checkpoint");
    }
    if (!arg(a, "--prefix-cache-eviction") && manual.gds !== false) {
      put(a, "--prefix-cache-eviction", "gds");
      if (!a.includes("--prefill-cost-coefficients")) {
        a.push("--prefill-cost-coefficients", "2.230e-5", "4.34e-6");
      }
      if (manual.leaf !== false && !a.includes("--prefix-cache-leaf-last")) {
        a.push("--prefix-cache-leaf-last");
        if (!arg(a, "--prefix-cache-leaf-idle-seconds")) {
          put(a, "--prefix-cache-leaf-idle-seconds", "60");
        }
      }
    }
  }

  // 6. Native CPU KV offloading 16 GiB default when no offloading/LMCache/opt-out is set.
  // Never overwrite an explicit `--kv-offloading-size 0` back to 16.
  const hasOffloadSize = locate(a, "--kv-offloading-size") !== null;
  const hasOffload = Boolean(
    arg(a, "--kv-offloading-backend") ||
    hasOffloadSize ||
    arg(a, "--kv-transfer-config") ||
    profile.lmcache?.enabled
  );
  if (!hasOffload && manual.cache !== "none" && manual.cache !== "lmcache" && manual.cache !== "custom") {
    put(a, "--kv-offloading-backend", "native");
    put(a, "--kv-offloading-size", "16");
  }
  return profile;
}
