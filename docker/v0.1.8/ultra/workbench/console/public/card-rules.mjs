// SPDX-License-Identifier: Apache-2.0
// Shared by the browser and the workbench server. Keep this module free of
// Node imports and IO. The 14 packaged templates own paths and engine defaults.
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

export function recommend(cardId, selection = {}) {
  const c = definition(cardId);
  const q4 = c.model === "qwen4";
  const weight = selection.weight ?? c.defaults.weight;
  const method = selection.method ?? c.defaults.method;
  const kv = selection.kv ?? "auto";
  const tp = Number(selection.tp ?? 4);
  const defaultSeqs = tp >= 8 && c.scene === "multi" ? (q4 ? 8 : 4) : c.defaults.seqs;
  const seqs = Number(selection.seqs ?? defaultSeqs);
  const nvWeight = q4 && weight === "nvfp4";
  const nvPreferred = nvWeight && method === "dflash";
  const resolvedKV = kv === "auto" ? (nvPreferred ? "nvfp4" : "fp8") : kv;
  const dcp = q4 ? (tp >= 8 ? 4 : tp >= 4 ? 2 : 1) : 1;
  // -1 asks the engine to fit the actual block pool up to the model's limit.
  // Explicit lengths imported via legacy IDs still override this recommendation.
  const fit = q4
    ? (seqs === 1 || resolvedKV === "nvfp4" || (nvPreferred && seqs === 4) || tp >= 8)
    : tp >= 8;
  const context = fit ? -1 : (!q4 && weight === "fp8" && method === "dspark") ? 196608 : 262144;
  const four = fourWay(c, {method, seqs});
  const draftTokens = method === "none" ? 0 : method === "mtp" ? (q4 ? 4 : 3) : 7;
  const batch = tp >= 8
    ? (q4 ? (resolvedKV === "nvfp4" ? 10240 : 9216) : 8192)
    : (q4 ? 5120 : 4096);
  return {weight, method, kv, tp, dcp, seqs, resolvedKV, context, draftTokens,
    batch, threshold: four ? 1920 : 0,
    cache: "native", cpuGiB: 16};
}

export function conflict(cardId, selection = {}) {
  const c = definition(cardId);
  const q4 = c.model === "qwen4";
  const {weight, method, kv, tp, seqs, resolvedKV} = recommend(cardId, selection);
  if (!["fp8", "nvfp4"].includes(weight)) return "权重格式应为 FP8 或 NVFP4";
  if (!["none", "mtp", "dflash", "dspark"].includes(method)) return "未知推测解码方法";
  if (q4 && method === "dspark") return "Qwen4 暂无匹配的 DSpark 草稿";
  if (!["auto", "fp8", "nvfp4"].includes(kv)) return "主 KV 仅支持自动、FP8 或 NVFP4";
  if (![1, 2, 4, 8].includes(tp)) return "并行卡数（TP）须为 1、2、4 或 8";
  if (!Number.isSafeInteger(seqs) || seqs < 1)
    return "并发数（seq）须为正整数";
  if (resolvedKV === "nvfp4" && !q4) return "Qwen3.8 仅支持 FP8 主 KV";
  if (selection.draftTokens != null && method !== "none") {
    const dt = Number(selection.draftTokens);
    if (!Number.isSafeInteger(dt) || dt < 1) return "草稿数须为正整数";
  }
  if (selection.cache === "lmcache" && (method !== "none" || resolvedKV !== "fp8"))
    return "LMCache 需要关闭推测解码并选择 FP8 主 KV";
  if (selection.context != null && !q4 && tp <= 4) {
    const max = recommend(cardId, selection).context;
    const size = tokenCount(selection.context);
    if (size < 0 || size > max) return `此 Qwen3.8 组合上下文上限为 ${max} tokens`;
  }
  return null;
}

// Only the managed options are singletons. Preserve the order, repeated
// occurrences and values of all unrelated options, including multi-value flags.
const aliases = new Map([
  ["-tp", "--tensor-parallel-size"], ["-pcp", "--prefill-context-parallel-size"],
  ["-dcp", "--decode-context-parallel-size"], ["-pp", "--pipeline-parallel-size"],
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
  const cache = profile.lmcache?.enabled === true ? "lmcache"
    : transfer || (backend && backend !== "native") ? "custom"
    : size != null || backend ? "native" : "none";
  const kv = arg(a, "--kv-cache-dtype", "auto");
  return {weight, method, kv: kv === "fp8_e4m3" ? "fp8" : kv,
    tp: Number(arg(a, "--tensor-parallel-size", 4)),
    seqs: Number(arg(a, "--max-num-seqs")), context: tokenCount(arg(a, "--max-model-len")),
    batch: Number(arg(a, "--max-num-batched-tokens")),
    threshold: Number(arg(a, "--long-prefill-token-threshold", 0)),
    draftTokens: Number(spec?.num_speculative_tokens ?? 0),
    draftModel: spec?.model === "${DRAFT_MODEL}" ? profile.defaultDraftModel : spec?.model,
    cache, cpuGiB: size == null ? null : Number(size)};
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
  return c.model === "qwen4" && s.weight === "nvfp4" && s.method === "dflash"
    && s.seqs === 4 && s.kv === "fp8" && s.context === -1;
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
  put(a, "--kv-cache-dtype", r.resolvedKV);
  if (r.resolvedKV === "nvfp4" || r.tp >= 8) {
    put(a, "--decode-context-parallel-size", dcp > 1 ? dcp : null);
    put(a, "--prefill-context-parallel-size", 1);
    if (r.resolvedKV === "nvfp4" && ![null, "[]"].includes(arg(a, "--kv-cache-dtype-skip-layers")))
      put(a, "--kv-cache-dtype-skip-layers", null);
  }
  put(a, "--max-num-seqs", r.seqs);
  put(a, "--max-model-len", context);
  put(a, "--max-num-batched-tokens", batch);
  put(a, "--long-prefill-token-threshold", threshold === 0 ? null : threshold);

  const env = profile.env ??= {};
  const gpuIds = Array.from({length: r.tp}, (_, i) => String(i)).join(",");
  env.CUDA_VISIBLE_DEVICES = gpuIds;
  if (profile.power) profile.power.gpus = gpuIds;
  if (r.tp >= 8) {
    env.NCCL_P2P_LEVEL = "SYS";
    env.NCCL_SOCKET_IFNAME = "lo";
    env.VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC = "1";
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
    put(a, "--kv-offloading-size", selection.cpuGiB ?? 16);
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
  return validateCard(profile);
}

export function validateCard(profile) {
  const cardId = identify(profile);
  if (!cardId) return profile;
  const c = definition(cardId);
  const a = profile.args;
  if (!Array.isArray(a) || !a[0] || !a.every(x => typeof x === "string" && !x.includes("\0")))
    throw Error("卡片缺少完整的模型参数");
  const s = selectionOf(profile);
  const reason = conflict(cardId, s);
  if (reason) throw Error(reason);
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
  const pcp = Number(arg(a, "--prefill-context-parallel-size", 1));
  const dcp = Number(arg(a, "--decode-context-parallel-size", 1));
  const pp = Number(arg(a, "--pipeline-parallel-size", 1));
  const util = Number(arg(a, "--gpu-memory-utilization", 0.91));
  if (![tp, pcp, dcp, pp].every(n => Number.isSafeInteger(n) && n > 0) ||
      tp % dcp || tp * pp * pcp > 8)
    throw Error("并行设置超出八卡范围或 DCP 不能整除 TP");
  if (pcp !== 1 || (!q4 && (tp >= 8 ? dcp > 2 : dcp !== 1)) || (q4 && dcp > Math.max(1, tp / 2)))
    throw Error(q4 ? "Qwen4 需要 PCP1，DCP 不能超过 KV 头复制倍数（TP4≤2、TP8≤4）" : "Qwen3.8 需要 PCP1，DCP 须为 1（TP8 可选 2）");
  if (tp >= 8 && a.includes("--enable-expert-parallel"))
    throw Error("8 卡无 NVLink 拓扑下 EP=8 Prefill 通信严重劣化，请关闭 --enable-expert-parallel 使用纯 TP8");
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
  if (s.kv === "nvfp4") {
    if (!validSm75Dcp)
      throw Error("NVFP4 主 KV 需要 TP4/DCP2 或 TP8/DCP4(或 DCP2)、PCP1、PP1 和 FP16");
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
  const nativeArgs = backend || s.cpuGiB != null;
  if (transfer && nativeArgs) throw Error("自定义连接器与原生 CPU KV 不能同时使用");
  if (s.cache === "native" && !(Number.isFinite(s.cpuGiB) && s.cpuGiB > 0))
    throw Error("原生 CPU KV 容量必须大于 0");
  if (profile.lmcache?.enabled && (transfer || nativeArgs))
    throw Error("LMCache 与原生 CPU KV 或自定义连接器互斥");
  if (String(transfer?.kv_connector ?? "").toLowerCase().includes("lmcache")
      && (s.method !== "none" || s.kv !== "fp8"))
    throw Error("LMCache 需要关闭推测解码并选择 FP8 主 KV");
  return profile;
}
