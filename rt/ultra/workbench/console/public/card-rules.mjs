// SPDX-License-Identifier: Apache-2.0
// Shared by the browser and the workbench server. Keep this module free of
// Node imports and IO. The 14 packaged templates own paths and engine defaults.
export const ENGINE_RUNTIMES = Object.freeze(["sm75-rt"]);
export const DEFAULT_ENGINE_RUNTIME = "sm75-rt";
export const DENSE_QUANT_MODES = Object.freeze(["int8-group128", "w8a16", "fp16"]);
export const LM_HEAD_QUANT_MODES = Object.freeze(["w8a16", "fp16", "int8-group128"]);
export const DEFAULT_SSD_CACHE_MAX_GB = 256;
export const DEFAULT_IMAGE_EMBED_CACHE_MB = 2048;
export const PLE_RAM_MODES = Object.freeze(["auto", "ram", "disk"]);
export const PREFILL_CHUNK_MODES = Object.freeze(["auto", "12288", "5120", "locked_2048"]);
export const VISION_RESIDENCY_MODES = Object.freeze(["ephemeral", "resident", "off"]);

// Lossless-AR guard (regex avoids embedding literal forbidden tokens).
const FORBIDDEN_AR_ENV_RE = /(?:INT8|FP8|COMPRESS(?:ED)?)[_-]*(?:AR|ALL[_-]*REDUCE)|(?:AR|ALL[_-]*REDUCE)[_-]*(?:INT8|FP8|COMPRESS(?:ED)?)/i;

export function normalizeSsdCacheDir(value) {
  const raw = String(value ?? "").trim();
  if (!raw) return "";
  if (/[\0\r\n]/.test(raw)) {
    throw Error("SSD 缓存目录包含非法控制字符");
  }
  return raw;
}

export function normalizeSsdCacheMaxGb(value, fallback = DEFAULT_SSD_CACHE_MAX_GB) {
  if (value === undefined || value === null || String(value).trim() === "") return fallback;
  const n = Number(value);
  if (!Number.isSafeInteger(n) || n < 1) {
    throw Error(`SSD 缓存配额上限无效: ${value} (须为大于等于 1 的整数 GiB)`);
  }
  return n;
}

export function normalizePleRamMode(value, fallback = "auto") {
  const raw = String(value ?? "").trim().toLowerCase();
  if (!raw) return fallback;
  if (raw === "auto") return "auto";
  if (["ram", "1", "true", "on"].includes(raw)) return "ram";
  if (["disk", "mmap", "0", "false", "off"].includes(raw)) return "disk";
  throw Error(`未知 PLE 驻留策略: ${value} (仅支持 auto、ram 或 disk)`);
}

export function pleRamModeToEnv(mode) {
  const m = normalizePleRamMode(mode);
  return m === "disk" ? "mmap" : m;
}

export function normalizePrefillChunkMode(value, modelKey = null, fallback = "auto") {
  const mk = String(modelKey ?? "").toLowerCase();
  if (mk === "muse_glimmer" || mk.includes("muse") || mk.includes("glimmer")) {
    return "locked_2048";
  }
  const raw = String(value ?? "").trim().toLowerCase();
  if (!raw || raw === "auto") return fallback;
  if (["12288", "12k", "1", "true", "on"].includes(raw)) return "12288";
  if (["5120", "5k", "0", "false", "off"].includes(raw)) return "5120";
  if (raw === "locked_2048") {
    throw Error("locked_2048 仅用于 Muse-Glimmer SWA-2048 安全锁定");
  }
  throw Error(`未知预填充块大小预设: ${value} (仅支持 auto、12288 或 5120)`);
}

export function prefillChunkModeToFlag(mode) {
  const raw = String(mode ?? "").trim().toLowerCase();
  if (raw === "locked_2048" || raw === "5120" || raw === "5k" || raw === "0" || raw === "false" || raw === "off") return "0";
  if (raw === "12288" || raw === "12k" || raw === "1" || raw === "true" || raw === "on") return "1";
  return "auto";
}

export function normalizeVisionResidencyMode(value, fallback = "ephemeral") {
  const raw = String(value ?? "").trim().toLowerCase();
  if (!raw || raw === "auto") return fallback;
  if (["ephemeral", "on", "1", "true", "yes"].includes(raw)) return "ephemeral";
  if (raw === "resident") return "resident";
  if (["off", "0", "false", "no", "disabled"].includes(raw)) return "off";
  throw Error(`未知视觉驻留模式: ${value} (仅支持 ephemeral、resident 或 off)`);
}

export function visionResidencyModeToEnv(mode) {
  const m = normalizeVisionResidencyMode(mode);
  return m === "off" ? "0" : m;
}

export function normalizeImageEmbedCacheMb(value, fallback = DEFAULT_IMAGE_EMBED_CACHE_MB) {
  if (value === undefined || value === null || String(value).trim() === "") return fallback;
  const n = Number(value);
  if (!Number.isSafeInteger(n) || n < 0) {
    throw Error(`图像特征缓存大小无效: ${value} (须为大于等于 0 的整数 MiB)`);
  }
  return n;
}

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
    throw Error(`每请求最大图片数无效: ${value} (须为 1..128 的整数)`);
  }
  return n;
}

export function normalizeMaxVideosPerPrompt(value, fallback = 2) {
  if (isAutoOrBlank(value)) return fallback;
  const n = Number(value);
  if (!Number.isSafeInteger(n) || n < 0 || n > 8) {
    throw Error(`每请求最大视频数无效: ${value} (须为 0..8 的整数)`);
  }
  return n;
}

export function normalizeVideoFps(value, fallback = 2) {
  if (isAutoOrBlank(value)) return fallback;
  const n = Number(value);
  if (!Number.isFinite(n) || n < 0.25 || n > 8) {
    throw Error(`视频采样帧率无效: ${value} (须在 0.25..8.0 之间)`);
  }
  return n;
}

export function normalizeVideoMaxFrames(value, fallback = 32) {
  if (isAutoOrBlank(value)) return fallback;
  const n = Number(value);
  if (!Number.isSafeInteger(n) || n < 4 || n > 128) {
    throw Error(`单个视频最大帧数无效: ${value} (须为 4..128 的整数)`);
  }
  return n;
}

export function normalizeEngineRuntime(value, fallback = DEFAULT_ENGINE_RUNTIME) {
  const raw = String(value ?? "").trim().toLowerCase();
  if (!raw) return fallback;
  if (raw === "sm75-rt" || raw === "sm75_rt" || raw === "rust" || raw === "rt") {
    return "sm75-rt";
  }
  throw Error(`未知或不支持的推理引擎运行时: ${value}（仅支持 sm75-rt）`);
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
    return "已内置原生 CPU KV 卸载，请关闭外部 LMCache 服务后再启用";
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
    const ssdDir = normalizeSsdCacheDir(selection.ssdCacheDir ?? profile?.ssdCacheDir ?? profile?.env?.SM75_SSD_CACHE_DIR);
    if (ssdDir) {
      normalizeSsdCacheMaxGb(selection.ssdCacheMaxGb ?? profile?.ssdCacheMaxGb ?? arg(args, "--ssd-cache-max-gb"));
    }
    const pleRaw = selection.pleRamMode ?? profile?.pleRamMode ?? profile?.env?.SM75_PLE_RAM_MODE;
    if (pleRaw !== undefined && pleRaw !== null && String(pleRaw).trim() !== "") {
      normalizePleRamMode(pleRaw);
    }
    const visRaw = selection.visionResidencyMode ?? profile?.visionResidencyMode;
    if (visRaw !== undefined && visRaw !== null && String(visRaw).trim() !== "") {
      normalizeVisionResidencyMode(visRaw);
    }
    const imgMbRaw = selection.imageEmbedCacheMb ?? profile?.imageEmbedCacheMb ?? profile?.env?.SM75_IMAGE_EMBED_CACHE_MB ?? arg(args, "--image-embed-cache-mb");
    if (imgMbRaw !== undefined && imgMbRaw !== null && String(imgMbRaw).trim() !== "") {
      normalizeImageEmbedCacheMb(imgMbRaw);
    }
    const maxImgRaw = selection.maxImagesPerPrompt ?? profile?.maxImagesPerPrompt ?? arg(args, "--max-images-per-prompt");
    if (!isAutoOrBlank(maxImgRaw)) normalizeMaxImagesPerPrompt(maxImgRaw);
    const maxVidRaw = selection.maxVideosPerPrompt ?? profile?.maxVideosPerPrompt ?? arg(args, "--max-videos-per-prompt");
    if (!isAutoOrBlank(maxVidRaw)) normalizeMaxVideosPerPrompt(maxVidRaw);
    const vidFpsRaw = selection.videoFps ?? profile?.videoFps ?? arg(args, "--video-fps");
    if (!isAutoOrBlank(vidFpsRaw)) normalizeVideoFps(vidFpsRaw);
    const vidFramesRaw = selection.videoMaxFrames ?? profile?.videoMaxFrames ?? arg(args, "--video-max-frames");
    if (!isAutoOrBlank(vidFramesRaw)) normalizeVideoMaxFrames(vidFramesRaw);
  } catch (err) {
    return err.message;
  }
  for (const envObj of [profile?.env, selection?.env]) {
    if (!envObj || typeof envObj !== "object") continue;
    for (const k of Object.keys(envObj)) {
      if (FORBIDDEN_AR_ENV_RE.test(k)) {
        return `禁止启用有损压缩集合通信环境变量: ${k}`;
      }
    }
  }
  const accumRaw = selection.moePrefillAccum ?? profile?.env?.SM75_MOE_PREFILL_ACCUM;
  if (accumRaw !== undefined && accumRaw !== null && String(accumRaw).trim() !== "" && String(accumRaw).trim().toLowerCase() !== "fp32") {
    return "SM75_MOE_PREFILL_ACCUM 仅允许无损默认值 fp32";
  }
  return null;
}

export const MODEL_SPECS = Object.freeze({
  qwen4: Object.freeze({
    model: "qwen4",
    modelFamily: "qwen4_exp",
    prefix: "qwen4-35b-a3b",
    displayName: "Qwen4-35B-A3B",
    arch: "qwen4",
    isMoe: true,
    kvLayout: "BLNHC",
    defaultKvForNvfp4: "fp8",
    allowedKv: Object.freeze(["auto", "fp16", "fp8", "nvfp4"]),
    allowedMethods: Object.freeze(["none", "mtp", "dflash"]),
    maxContext: 1048576,
    defaultContext: -1,
    defaultParser: "qwen4",
    dflashDraftTokens: 7,
    mtpMethod: "mtp",
    mtpDraftTokens: 4,
    defaultVision: "auto",
  }),
  qwen38: Object.freeze({
    model: "qwen38",
    modelFamily: "qwen3_5",
    prefix: "qwen38-27b",
    displayName: "Qwen3.8-27B",
    arch: "qwen38",
    isMoe: false,
    kvLayout: "LBNHC",
    defaultKvForNvfp4: "fp8",
    allowedKv: Object.freeze(["auto", "fp16", "fp8"]),
    allowedMethods: Object.freeze(["none", "mtp", "dflash", "dspark"]),
    maxContext: 262144,
    defaultContext: -1,
    defaultParser: "qwen3-coder",
    dflashDraftTokens: 7,
    mtpMethod: "qwen3_5_mtp",
    mtpDraftTokens: 3,
    defaultVision: "auto",
  }),
  muse_glimmer: Object.freeze({
    model: "muse_glimmer",
    modelFamily: "muse_glimmer",
    prefix: "muse-glimmer-1.5-30b",
    displayName: "Muse-Glimmer-1.5-30B",
    arch: "muse_glimmer",
    isMoe: false,
    kvLayout: null,
    defaultKvForNvfp4: "fp8",
    allowedKv: Object.freeze(["auto", "fp16", "fp8", "nvfp4"]),
    allowedMethods: Object.freeze(["none", "dflash"]),
    maxContext: 1048576,
    defaultContext: 262144,
    defaultParser: "muse_glimmer",
    dflashDraftTokens: 15,
    mtpMethod: null,
    mtpDraftTokens: 0,
    defaultVision: "ephemeral",
  }),
});

export function detectModelKey(profile) {
  const family = String(profile?.modelFamily || "").toLowerCase();
  if (family === "muse_glimmer" || family.includes("muse") || family.includes("glimmer")) return "muse_glimmer";
  if (family.includes("qwen4")) return "qwen4";
  if (family.includes("qwen3_5") || family.includes("qwen3_8") || family.includes("qwen38")) return "qwen38";
  const args = Array.isArray(profile?.args) ? profile.args : [];
  const rawPath = args[0] === "${MODEL}" ? (profile?.defaultModel || "") : (args[0] || profile?.defaultModel || "");
  const modelPath = String(rawPath).toLowerCase();
  if (modelPath.includes("muse") || modelPath.includes("glimmer")) return "muse_glimmer";
  if (modelPath.includes("qwen4")) return "qwen4";
  if (/qwen3[._]?[58]/.test(modelPath)) return "qwen38";
  return null;
}

export function isMuseModelConfig(config) {
  if (!config || typeof config !== "object") return false;
  const topType = String(config.model_type || "").toLowerCase();
  const textType = String(config.text_config?.model_type || "").toLowerCase();
  if (topType === "muse_glimmer" || topType === "muse_glimmer_text" || textType === "muse_glimmer_text") {
    return true;
  }
  const archs = Array.isArray(config.architectures) ? config.architectures : [];
  return archs.some(a => /MuseGlimmerForConditionalGeneration|muse_glimmer/i.test(String(a)));
}

export function isMuseDraftConfig(config) {
  if (!config || typeof config !== "object") return false;
  const archs = Array.isArray(config.architectures) ? config.architectures : [];
  return archs.some(a => String(a) === "DFlash2DraftModel");
}

function defaultTopologyFor(modelKey, scene, gpuCount) {
  if (modelKey === "muse_glimmer") {
    if (gpuCount != null && Number.isFinite(Number(gpuCount)) && Number(gpuCount) > 0) {
      const n = Number(gpuCount);
      if (n <= 1) return {tp: 1, dp: 1};
      if (n === 2) return {tp: 2, dp: 1};
      if (n >= 8) return scene === "multi" ? {tp: 4, dp: 2} : {tp: 8, dp: 1};
      return scene === "multi" ? {tp: 2, dp: 2} : {tp: 4, dp: 1};
    }
    return scene === "multi" ? {tp: 2, dp: 2} : {tp: 4, dp: 1};
  }
  return {tp: 4, dp: 1};
}

export function formatSm75RtPreview(profile) {
  if (!profile || !Array.isArray(profile.args) || !profile.args[0]) return [];
  const a = profile.args;
  const modelPath = String(a[0]);
  const modelKey = detectModelKey(profile) || "qwen38";
  const specInfo = MODEL_SPECS[modelKey];
  const isQ4 = modelKey === "qwen4";
  const isMuse = modelKey === "muse_glimmer";
  const arch = specInfo.arch;
  const quant = (profile.format || (/nvfp4/i.test(modelPath) ? "nvfp4" : "fp8")).toLowerCase();
  const denseQuant = normalizeDenseQuant(profile.denseQuant ?? profile.env?.SM75_DENSE_QUANT);
  const lmHeadQuant = normalizeLmHeadQuant(profile.lmHeadQuant ?? profile.env?.SM75_LM_HEAD_QUANT);
  const kv = String(arg(a, "--kv-cache-dtype", "fp8")).toLowerCase();
  const tp = Number(arg(a, "--tensor-parallel-size", 4)) || 4;
  const epExplicit = arg(a, "--expert-parallel-size") ?? arg(a, "--ep");
  const ep = epExplicit != null && epExplicit !== "" && Number.isFinite(Number(epExplicit))
    ? Math.max(1, Number(epExplicit))
    : (a.includes("--enable-expert-parallel") && isQ4 ? (tp >= 8 ? 4 : tp) : 1);
  const dcpExplicit = arg(a, "--decode-context-parallel-size");
  const dcp = dcpExplicit != null && dcpExplicit !== "" && Number.isFinite(Number(dcpExplicit))
    ? Math.max(1, Number(dcpExplicit))
    : defaultDcpFor(modelKey, tp);
  const dp = Number(arg(a, "--data-parallel-size", 1)) || 1;
  const seqs = String(arg(a, "--max-num-seqs", 4));
  const batchRaw = arg(a, "--max-num-batched-tokens");
  let batch = batchRaw != null && batchRaw !== "" ? String(batchRaw) : String(isQ4 ? 5120 : isMuse ? 2048 : 4096);
  if (isMuse) {
    const parsedBatch = Number(batch);
    batch = Number.isFinite(parsedBatch) && parsedBatch > 0 && parsedBatch <= 2048
      ? String(Math.floor(parsedBatch))
      : "2048";
  }
  const chunkMode = isMuse
    ? "locked_2048"
    : normalizePrefillChunkMode(arg(a, "--prefill-chunk-12k") ?? profile.prefillChunkMode ?? profile.env?.SM75_PREFILL_CHUNK_12K, modelKey, "auto");
  const chunkFlag = prefillChunkModeToFlag(chunkMode);
  const manualBatchPinned =
    profile?.cardEditor?.manual?.batch !== undefined &&
    profile?.cardEditor?.manual?.batch !== null &&
    String(profile?.cardEditor?.manual?.batch).trim() !== "";
  const defaultQwen4BatchSizes = new Set(["5120", "6400", "9216", "10240", "11520"]);
  const omitMaxBatched =
    isQ4 &&
    tp >= 4 &&
    chunkMode === "auto" &&
    !manualBatchPinned &&
    (batchRaw == null || batchRaw === "" || defaultQwen4BatchSizes.has(String(batchRaw)));
  if (
    isQ4 &&
    tp >= 4 &&
    chunkMode === "12288" &&
    !manualBatchPinned &&
    (batchRaw == null || batchRaw === "" || defaultQwen4BatchSizes.has(String(batchRaw)))
  ) {
    batch = "12288";
  }
  const vramTier = resolveVramTier({ totalMiB: profile?.totalMiB, gpus: profile?.gpus }).tier;
  const recMaxImages = recommendedMaxImagesPerPrompt(modelKey, { tp, vramTier, seqs: Number(seqs) || 1, weight: quant });
  const recVideo = recommendedVideoConfig(modelKey, { tp, vramTier, seqs: Number(seqs) || 1, weight: quant });
  let mmObj = null;
  const mmRaw = arg(a, "--limit-mm-per-prompt");
  if (mmRaw) {
    try {
      const parsed = JSON.parse(mmRaw);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) mmObj = parsed;
    } catch {}
  }
  const directMaxImages = arg(a, "--max-images-per-prompt");
  let parsedMaxImages = null;
  if (!isAutoOrBlank(directMaxImages) && Number.isSafeInteger(Number(directMaxImages)) && Number(directMaxImages) >= 0) {
    parsedMaxImages = Number(directMaxImages);
  } else if (!isAutoOrBlank(profile?.maxImagesPerPrompt) && Number.isSafeInteger(Number(profile.maxImagesPerPrompt)) && Number(profile.maxImagesPerPrompt) >= 0) {
    parsedMaxImages = Number(profile.maxImagesPerPrompt);
  } else if (mmObj && Object.hasOwn(mmObj, "image") && mmObj.image !== null && mmObj.image !== "") {
    const img = Number(typeof mmObj.image === "object" ? mmObj.image?.count : mmObj.image);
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
  const directMaxVideos = arg(a, "--max-videos-per-prompt");
  let parsedMaxVideos = null;
  if (!isAutoOrBlank(directMaxVideos) && Number.isSafeInteger(Number(directMaxVideos)) && Number(directMaxVideos) >= 0) {
    parsedMaxVideos = Number(directMaxVideos);
  } else if (!isAutoOrBlank(profile?.maxVideosPerPrompt) && Number.isSafeInteger(Number(profile.maxVideosPerPrompt)) && Number(profile.maxVideosPerPrompt) >= 0) {
    parsedMaxVideos = Number(profile.maxVideosPerPrompt);
  } else if (mmObj && Object.hasOwn(mmObj, "video") && mmObj.video !== null && mmObj.video !== "") {
    const vid = Number(typeof mmObj.video === "object" ? mmObj.video?.count : mmObj.video);
    if (Number.isSafeInteger(vid) && vid >= 0) parsedMaxVideos = vid;
  }
  const directVideoFps = arg(a, "--video-fps");
  const rawVideoFps = !isAutoOrBlank(directVideoFps) ? Number(directVideoFps)
    : !isAutoOrBlank(profile?.videoFps) ? Number(profile.videoFps)
    : NaN;
  const videoFps = Number.isFinite(rawVideoFps) && rawVideoFps > 0
    ? Math.min(8, Math.max(0.25, rawVideoFps))
    : recVideo.videoFps;
  const directVideoMaxFrames = arg(a, "--video-max-frames");
  const rawVideoMaxFrames = !isAutoOrBlank(directVideoMaxFrames) ? Number(directVideoMaxFrames)
    : !isAutoOrBlank(profile?.videoMaxFrames) ? Number(profile.videoMaxFrames)
    : NaN;
  const videoMaxFrames = Number.isSafeInteger(rawVideoMaxFrames) && rawVideoMaxFrames > 0
    ? Math.min(128, Math.max(4, rawVideoMaxFrames))
    : recVideo.videoMaxFrames;
  const ssdDir = normalizeSsdCacheDir(arg(a, "--ssd-cache-dir") ?? profile.ssdCacheDir ?? profile.env?.SM75_SSD_CACHE_DIR);
  const ssdMaxGb = ssdDir
    ? normalizeSsdCacheMaxGb(arg(a, "--ssd-cache-max-gb") ?? profile.ssdCacheMaxGb, DEFAULT_SSD_CACHE_MAX_GB)
    : null;
  const imageEmbedCacheMb = normalizeImageEmbedCacheMb(
    arg(a, "--image-embed-cache-mb") ?? profile.imageEmbedCacheMb ?? profile.env?.SM75_IMAGE_EMBED_CACHE_MB,
    DEFAULT_IMAGE_EMBED_CACHE_MB,
  );
  const thresholdRaw = arg(a, "--long-prefill-token-threshold");
  let threshold = thresholdRaw != null && thresholdRaw !== "" && Number.isFinite(Number(thresholdRaw))
    ? String(Number(thresholdRaw))
    : String(Number(seqs) <= 1 ? 0 : (isQ4 ? 1920 : 2048));
  if (isMuse && Number(threshold) > Number(batch)) threshold = batch;
  const util = String(arg(a, "--gpu-memory-utilization", "0.91"));
  const maxLen = String(arg(a, "--max-model-len", "-1"));
  const cpuRaw = arg(a, "--cpu-kv-offload-gib") ?? arg(a, "--kv-offloading-size");
  const cpuGiB = cpuRaw != null && cpuRaw !== "" && Number.isFinite(Number(cpuRaw))
    ? String(Number(cpuRaw))
    : String(profile.cardEditor?.manual?.cache === "none" ? 0 : 16);
  const cliVision = String(arg(a, "--vision", "") ?? "").trim().toLowerCase();
  const propVision = String(profile?.visionResidencyMode ?? "").trim().toLowerCase();
  const envVision = String(profile?.env?.SM75_VISION ?? "").trim().toLowerCase();
  const visionDisabled = visionDisabledByLimit
    || ["off", "0", "false", "no", "disabled"].includes(cliVision)
    || (!["on", "1", "true", "yes", "ephemeral", "resident"].includes(cliVision) && (
      profile?.disableVision === true ||
      profile?.vision === "off" ||
      profile?.vision === false ||
      ["off", "0", "false", "no", "disabled"].includes(propVision) ||
      ["0", "off", "false", "no", "disabled"].includes(envVision)
    ));
  const directMethod = String(arg(a, "--speculative-method") ?? arg(a, "--spec-method") ?? "").toLowerCase();
  const directDraft = arg(a, "--speculative-draft-model") ?? arg(a, "--draft-model");
  const directNumSpec = arg(a, "--num-speculative-tokens") ?? arg(a, "--num-spec-tokens");
  let spec = null;
  try { spec = JSON.parse(arg(a, "--speculative-config") || "null"); } catch {}
  const rawMethod = directMethod || String(spec?.method || "off").toLowerCase();
  const specMethod = rawMethod === "qwen3_5_mtp" ? "mtp" : (rawMethod === "dflash" || rawMethod === "dflash2") ? "dflash2" : (rawMethod === "none" ? "off" : rawMethod);
  const draftModel = directDraft ?? spec?.model ?? null;
  const numSpecTokens = directNumSpec ?? spec?.num_speculative_tokens ?? (specMethod === "dflash2" && isMuse ? 15 : null);
  let hfOv = null;
  try { hfOv = JSON.parse(arg(a, "--hf-overrides") || "null"); } catch {}
  const moeTopK = hfOv?.text_config?.num_experts_per_tok ?? hfOv?.num_experts_per_tok ?? null;
  const servedName = arg(a, "--served-model-name") || modelPath.split("/").filter(Boolean).at(-1) || (isMuse ? "Muse-Glimmer-1.5-30B-NVFP4" : "Qwen4-35B-A3B-NVFP4");
  const toolParser = String(arg(a, "--parser", "") || arg(a, "--tool-call-parser", "") || arg(a, "--reasoning-parser", "")).toLowerCase();
  const parser = (toolParser.includes("muse") || toolParser.includes("glimmer")) ? "muse_glimmer"
    : toolParser.includes("coder") ? "qwen3-coder"
    : toolParser.includes("qwen4") ? "qwen4"
    : isMuse ? "muse_glimmer" : "qwen4";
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
  ];
  if (isMuse) {
    out.push("--max-num-batched-tokens", batch, "--long-prefill-token-threshold", threshold);
  } else if (omitMaxBatched) {
    out.push("--long-prefill-token-threshold", threshold, "--prefill-chunk-12k", chunkFlag);
  } else {
    out.push("--max-num-batched-tokens", batch, "--long-prefill-token-threshold", threshold, "--prefill-chunk-12k", chunkFlag);
  }
  out.push(
    "--gpu-memory-utilization", util,
    "--cpu-kv-offload-gib", cpuGiB,
    "--image-embed-cache-mb", String(imageEmbedCacheMb),
    ...(isMuse ? ["--speculative-method", specMethod] : ["--spec-method", specMethod]),
    "--tp", String(tp),
    "--ep", String(ep),
    "--dcp", String(dcp),
    "--dp", String(dp),
    "--max-images-per-prompt", maxImages,
    "--parser", parser,
    "--host", host,
    "--port", port,
  );
  const maxVideos = visionDisabled ? 0 : (parsedMaxVideos != null ? Math.min(8, Math.max(0, parsedMaxVideos)) : recVideo.maxVideos);
  out.push("--max-videos-per-prompt", String(maxVideos));
  if (!visionDisabled && maxVideos > 0) {
    out.push(
      "--video-fps", String(videoFps),
      "--video-max-frames", String(videoMaxFrames),
    );
  }
  if (ssdDir) {
    out.push("--ssd-cache-dir", ssdDir, "--ssd-cache-max-gb", String(ssdMaxGb));
  }
  if (moeTopK != null) out.push("--moe-top-k", String(moeTopK));
  if (draftModel) out.push(isMuse ? "--speculative-draft-model" : "--draft-model", String(draftModel));
  if (numSpecTokens != null) out.push(isMuse ? "--num-speculative-tokens" : "--num-spec-tokens", String(numSpecTokens));
  if (visionDisabled) out.push("--vision", "off");
  return out;
}

const Q4 = "qwen4-35b-a3b";
const Q38 = "qwen38-27b";
const MUSE = "muse-glimmer-1.5-30b";

function card(prefix, scene, weight, seqs) {
  const q4 = prefix === Q4;
  return Object.freeze({
    id: `${prefix}-${scene}`,
    name: `${q4 ? "Qwen4-35B-A3B" : "Qwen3.8-27B"} · ${scene === "long" ? "长上下文" : "多并发"}`,
    model: q4 ? "qwen4" : "qwen38", modelFamily: q4 ? "qwen4_exp" : "qwen3_5", scene,
    defaults: Object.freeze({weight, method: "dflash", kv: "fp8", seqs}),
  });
}

export const MUSE_TEMPLATE_IDS = Object.freeze([`${MUSE}-long`, `${MUSE}-multi`]);

export const CARDS = Object.freeze([
  card(Q4, "long", "nvfp4", 1), card(Q4, "multi", "fp8", 4),
  card(Q38, "long", "nvfp4", 1), card(Q38, "multi", "fp8", 2),
  Object.freeze({
    id: `${MUSE}-long`,
    name: "Muse-Glimmer-1.5-30B · 长上下文",
    model: "muse_glimmer",
    modelFamily: "muse_glimmer",
    scene: "long",
    defaults: Object.freeze({
      weight: "nvfp4",
      method: "dflash",
      kv: "fp8",
      tp: 4,
      dp: 1,
      seqs: 1,
      context: 262144,
      draftTokens: 15,
      vision: "ephemeral",
      specAdaptive: true,
    }),
  }),
  Object.freeze({
    id: `${MUSE}-multi`,
    name: "Muse-Glimmer-1.5-30B · 多并发",
    model: "muse_glimmer",
    modelFamily: "muse_glimmer",
    scene: "multi",
    defaults: Object.freeze({
      weight: "nvfp4",
      method: "dflash",
      kv: "fp8",
      tp: 2,
      dp: 2,
      seqs: 4,
      context: 131072,
      draftTokens: 15,
      vision: "ephemeral",
      specAdaptive: true,
    }),
  }),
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

function defaultEpFor(modelOrQ4, tp) {
  const isQ4 = modelOrQ4 === true || modelOrQ4 === "qwen4" || modelOrQ4 === "qwen4_exp";
  if (!isQ4) return 1;
  if (tp >= 8) return 4;
  if (tp === 4) return 4;
  if (tp === 2) return 2;
  return 1;
}

function defaultDcpFor(modelOrQ4, tp) {
  if (modelOrQ4 === "muse_glimmer") return 1;
  const isQ4 = modelOrQ4 === true || modelOrQ4 === "qwen4" || modelOrQ4 === "qwen4_exp";
  if (isQ4) return tp >= 8 ? 4 : tp >= 4 ? 2 : 1;
  return tp >= 8 ? 4 : 1;
}

function parseEpValue(raw, modelOrQ4, tp) {
  const isQ4 = modelOrQ4 === true || modelOrQ4 === "qwen4" || modelOrQ4 === "qwen4_exp";
  const defEp = defaultEpFor(modelOrQ4, tp);
  if (raw === undefined || raw === null || raw === "") return defEp;
  if (raw === false || raw === "false" || raw === "no") return 1;
  if (raw === true || raw === "true" || raw === "yes") return isQ4 ? defEp : Math.max(2, tp);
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
  const modelKey = c.model;
  const specInfo = MODEL_SPECS[modelKey];
  const q4 = modelKey === "qwen4";
  const isMuse = modelKey === "muse_glimmer";
  const weight = selection.weight ?? c.defaults.weight;
  const rawMethod = selection.method ?? c.defaults.method;
  const method = rawMethod === "dflash2" ? "dflash" : rawMethod;
  const kv = selection.kv ?? c.defaults.kv ?? "fp8";
  const gpuHint = selection.hostGpuCount ?? (Array.isArray(selection.gpus) && selection.gpus.length ? selection.gpus.length : null);
  const defTopo = (selection.tp == null && selection.dp == null)
    ? defaultTopologyFor(modelKey, c.scene, gpuHint)
    : {tp: c.defaults.tp ?? 4, dp: c.defaults.dp ?? 1};
  const tp = Number(selection.tp ?? defTopo.tp);
  const dp = Number(selection.dp ?? (selection.tp != null ? 1 : defTopo.dp));
  const defaultSeqs = !isMuse && tp >= 8 && c.scene === "multi" ? (q4 ? 8 : 4) : c.defaults.seqs;
  const seqs = Number(selection.seqs ?? defaultSeqs);
  const resolvedKV = kv === "auto" ? "fp8" : kv;
  const dcp = selection.dcp != null && selection.dcp !== "" ? Number(selection.dcp) : defaultDcpFor(modelKey, tp);
  const ep = parseEpValue(selection.ep, modelKey, tp);
  const context = isMuse ? c.defaults.context : -1;
  const draftTokens = method === "none" ? 0 : isMuse ? specInfo.dflashDraftTokens : method === "mtp" ? (q4 ? 4 : 3) : 7;
  const prefillChunkMode = isMuse
    ? "locked_2048"
    : normalizePrefillChunkMode(selection.prefillChunkMode, modelKey, "auto");
  const baseBatch = isMuse
    ? 2048
    : tp >= 8
      ? (q4 ? (resolvedKV === "nvfp4" ? 10240 : 9216) : 8192)
      : (q4 ? 5120 : 4096);
  const baseThreshold = seqs <= 1
    ? 0
    : isMuse
      ? 2048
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
    batch = isMuse ? 2048 : (tp >= 8 ? (q4 ? (resolvedKV === "nvfp4" ? 11520 : 10240) : 10240) : (q4 ? 6400 : 5120));
    threshold = seqs <= 1 ? 0 : isMuse ? 2048 : (tp >= 8 ? (q4 ? 3200 : 2560) : 2560);
    gpuUtil = 0.93;
    cpuGiB = 8;
  }
  if (!isMuse && prefillChunkMode === "12288") {
    batch = 12288;
  } else if (!isMuse && prefillChunkMode === "5120") {
    batch = 5120;
  }
  if (isMuse) {
    batch = 2048;
    threshold = Math.min(threshold, 2048);
  }
  const denseQuant = normalizeDenseQuant(selection.denseQuant ?? "int8-group128");
  const lmHeadQuant = normalizeLmHeadQuant(selection.lmHeadQuant ?? "w8a16");
  const ssdCacheDir = normalizeSsdCacheDir(selection.ssdCacheDir ?? "");
  const ssdCacheMaxGb = normalizeSsdCacheMaxGb(selection.ssdCacheMaxGb, DEFAULT_SSD_CACHE_MAX_GB);
  const pleRamMode = normalizePleRamMode(selection.pleRamMode, "auto");
  const visionResidencyMode = selection.disableVision === true
    ? "off"
    : normalizeVisionResidencyMode(selection.visionResidencyMode ?? selection.vision, "ephemeral");
  const imageEmbedCacheMb = normalizeImageEmbedCacheMb(selection.imageEmbedCacheMb, DEFAULT_IMAGE_EMBED_CACHE_MB);
  const recMaxImages = recommendedMaxImagesPerPrompt(modelKey, {tp, vramTier, seqs, weight});
  const recVideo = recommendedVideoConfig(modelKey, {tp, vramTier, seqs, weight});
  const maxImagesPerPrompt = normalizeMaxImagesPerPrompt(selection.maxImagesPerPrompt, recMaxImages);
  const maxVideosPerPrompt = normalizeMaxVideosPerPrompt(selection.maxVideosPerPrompt, recVideo.maxVideos);
  const videoFps = normalizeVideoFps(selection.videoFps, recVideo.videoFps);
  const videoMaxFrames = normalizeVideoMaxFrames(selection.videoMaxFrames, recVideo.videoMaxFrames);
  return {weight, method, kv, tp, dp, dcp, ep, seqs, resolvedKV, context, draftTokens,
    batch, threshold, gpuUtil, vramTier, denseQuant, lmHeadQuant,
    ssdCacheDir, ssdCacheMaxGb, pleRamMode, prefillChunkMode, visionResidencyMode, imageEmbedCacheMb,
    maxImagesPerPrompt, maxVideosPerPrompt, videoFps, videoMaxFrames,
    cache: "native", cpuGiB, engineRuntime: "sm75-rt",
    ...(isMuse ? {vision: visionResidencyMode, specAdaptive: method === "dflash" ? (selection.specAdaptive ?? true) : false} : {})};
}

export function conflict(cardId, selection = {}) {
  const c = definition(cardId);
  const modelKey = c.model;
  const q4 = modelKey === "qwen4";
  const isMuse = modelKey === "muse_glimmer";
  let rec;
  try {
    if (selection.engineRuntime !== undefined) normalizeEngineRuntime(selection.engineRuntime);
    if (selection.denseQuant !== undefined) normalizeDenseQuant(selection.denseQuant);
    if (selection.lmHeadQuant !== undefined) normalizeLmHeadQuant(selection.lmHeadQuant);
    if (selection.ssdCacheDir !== undefined) normalizeSsdCacheDir(selection.ssdCacheDir);
    if (selection.ssdCacheMaxGb !== undefined) normalizeSsdCacheMaxGb(selection.ssdCacheMaxGb);
    if (selection.pleRamMode !== undefined) normalizePleRamMode(selection.pleRamMode);
    if (!isMuse && selection.prefillChunkMode !== undefined) normalizePrefillChunkMode(selection.prefillChunkMode, modelKey);
    if (selection.visionResidencyMode !== undefined) normalizeVisionResidencyMode(selection.visionResidencyMode);
    if (selection.imageEmbedCacheMb !== undefined) normalizeImageEmbedCacheMb(selection.imageEmbedCacheMb);
    if (!isAutoOrBlank(selection.maxImagesPerPrompt)) normalizeMaxImagesPerPrompt(selection.maxImagesPerPrompt);
    if (!isAutoOrBlank(selection.maxVideosPerPrompt)) normalizeMaxVideosPerPrompt(selection.maxVideosPerPrompt);
    if (!isAutoOrBlank(selection.videoFps)) normalizeVideoFps(selection.videoFps);
    if (!isAutoOrBlank(selection.videoMaxFrames)) normalizeVideoMaxFrames(selection.videoMaxFrames);
    rec = recommend(cardId, selection);
  } catch (err) {
    return err.message;
  }
  const {weight, method, kv, tp, dp, dcp, ep, seqs, resolvedKV} = rec;
  if (!["fp8", "nvfp4"].includes(weight)) return "权重格式应为 FP8 或 NVFP4";
  if (!["none", "mtp", "dflash", "dspark"].includes(method)) return "未知推测解码方法";
  if (q4 && method === "dspark") return "Qwen4 暂无匹配的 DSpark 草稿";
  if (isMuse && !["none", "dflash"].includes(method)) return "Muse-Glimmer-1.5-30B 仅支持 DFlash-2 或关闭推测解码";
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
  const museAllowedDcp = [1];
  if (isMuse && !museAllowedDcp.includes(dcp))
    return "Muse-Glimmer 当前仅支持 DCP=1";
  const q38AllowedDcp = tp === 1 ? [1] : tp <= 4 ? [1, 2] : [1, 2, 4];
  if (!q4 && !isMuse && !q38AllowedDcp.includes(dcp))
    return "Qwen3.8 需要 DCP=1（TP2/4 可选 1 或 2，TP8 可选 1、2 或 4）";
  if (selection.cache === "lmcache")
    return "已内置原生 CPU KV 卸载，请关闭外部 LMCache 服务后再启用";
  if (!q4 && (selection.ep === true || selection.ep === "true" || selection.ep === "yes" || ep > 1))
    return isMuse ? "Muse-Glimmer-1.5-30B 为稠密模型，不支持专家并行（EP > 1）" : "仅 Qwen4 MoE 模型支持专家并行（EP）";
  if (!Number.isSafeInteger(ep) || ![1, 2, 4, 8].includes(ep) || ep > tp || tp % ep !== 0) {
    return "专家并行（EP）须为 1、2、4 或 8，且不能超过 TP 并能整除 TP";
  }
  if (q4 && weight === "fp8" && tp >= 8 && ep === 1)
    return "Qwen4-FP8 在 TP8 下不支持 EP=1，请使用 EP=4 或 EP=8";
  if (q4 && tp === 8 && ep !== 4 && ep !== 8 && weight === "fp8")
    return "Qwen4-FP8 在 TP8 下须使用 EP=4 或 EP=8";
  if (!Number.isSafeInteger(seqs) || seqs < 1)
    return "并发数（seq）须为正整数";
  if (resolvedKV === "nvfp4" && !q4 && !isMuse) return "Qwen3.8 仅支持 FP8 主 KV";
  if (resolvedKV === "nvfp4" && q4 && tp < 2) return "NVFP4 主 KV 至少需要 TP2";
  if (selection.draftTokens != null && method !== "none") {
    const dt = Number(selection.draftTokens);
    if (!Number.isSafeInteger(dt) || dt < 1) return "草稿数须为正整数";
  }
  if (selection.cache === "lmcache" && (method !== "none" || resolvedKV !== "fp8"))
    return "LMCache 需要关闭推测解码并选择 FP8 主 KV";
  if (selection.context != null) {
    const size = tokenCount(selection.context);
    if (isMuse) {
      if (size !== -1 && (!Number.isFinite(size) || size <= 0 || size > 1048576))
        return "Muse-Glimmer-1.5-30B 上下文上限为 1048576 tokens";
    } else if (!q4 && tp <= 4) {
      const max = (weight === "fp8" && method === "dspark") ? 196608 : 262144;
      if (size !== -1 && (size < 0 || size > max)) return `此 Qwen3.8 组合上下文上限为 ${max} tokens`;
    }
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
  const method = !spec ? "none" : spec.method === "qwen3_5_mtp" ? "mtp" : spec.method === "dflash2" ? "dflash" : spec.method;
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
  const modelKey = detectModelKey(profile) || "qwen38";
  const epRaw = arg(a, "--expert-parallel-size");
  const ep = epRaw != null && epRaw !== "" && Number.isFinite(Number(epRaw))
    ? Number(epRaw)
    : a.includes("--enable-expert-parallel") ? defaultEpFor(modelKey, tp) : 1;
  const dcpRaw = arg(a, "--decode-context-parallel-size");
  const dcp = dcpRaw != null && dcpRaw !== "" && Number.isFinite(Number(dcpRaw))
    ? Number(dcpRaw)
    : defaultDcpFor(modelKey, tp);
  const ssdCacheDir = normalizeSsdCacheDir(
    arg(a, "--ssd-cache-dir") ?? profile?.ssdCacheDir ?? profile?.env?.SM75_SSD_CACHE_DIR,
  );
  const ssdCacheMaxGb = normalizeSsdCacheMaxGb(
    arg(a, "--ssd-cache-max-gb") ?? profile?.ssdCacheMaxGb,
    DEFAULT_SSD_CACHE_MAX_GB,
  );
  const pleRamMode = normalizePleRamMode(
    profile?.pleRamMode ?? profile?.env?.SM75_PLE_RAM_MODE,
    "auto",
  );
  const prefillChunkMode = modelKey === "muse_glimmer"
    ? "locked_2048"
    : normalizePrefillChunkMode(
        arg(a, "--prefill-chunk-12k") ?? profile?.prefillChunkMode ?? profile?.env?.SM75_PREFILL_CHUNK_12K,
        modelKey,
        "auto",
      );
  const cliVisRaw = arg(a, "--vision");
  const visionResidencyMode = profile?.disableVision === true || profile?.vision === false || profile?.vision === "off"
    ? "off"
    : normalizeVisionResidencyMode(
        cliVisRaw ?? profile?.visionResidencyMode ?? profile?.env?.SM75_VISION,
        "ephemeral",
      );
  const imageEmbedCacheMb = normalizeImageEmbedCacheMb(
    arg(a, "--image-embed-cache-mb") ?? profile?.imageEmbedCacheMb ?? profile?.env?.SM75_IMAGE_EMBED_CACHE_MB,
    DEFAULT_IMAGE_EMBED_CACHE_MB,
  );
  const seqs = Number(arg(a, "--max-num-seqs"));
  const vramTier = resolveVramTier({ totalMiB: profile?.totalMiB, gpus: profile?.gpus }).tier;
  const recMaxImages = recommendedMaxImagesPerPrompt(modelKey, { tp, vramTier, seqs, weight });
  const recVideo = recommendedVideoConfig(modelKey, { tp, vramTier, seqs, weight });
  let mm = {};
  const mmRaw = arg(a, "--limit-mm-per-prompt");
  if (mmRaw) {
    try { mm = parseObject(mmRaw, "--limit-mm-per-prompt") || {}; } catch { mm = {}; }
  }
  const directMaxImg = arg(a, "--max-images-per-prompt");
  const mmImgVal = typeof mm.image === "object" && mm.image !== null ? mm.image.count : mm.image;
  const rawMaxImg = !isAutoOrBlank(directMaxImg) ? directMaxImg
    : !isAutoOrBlank(profile?.maxImagesPerPrompt) ? profile.maxImagesPerPrompt
    : !isAutoOrBlank(mmImgVal) ? mmImgVal
    : null;
  const maxImagesPerPrompt = rawMaxImg !== null && Number(rawMaxImg) === 0
    ? null
    : normalizeMaxImagesPerPrompt(rawMaxImg, recMaxImages);
  const directMaxVid = arg(a, "--max-videos-per-prompt");
  const mmVidVal = typeof mm.video === "object" && mm.video !== null ? mm.video.count : mm.video;
  const rawMaxVid = !isAutoOrBlank(directMaxVid) ? directMaxVid
    : !isAutoOrBlank(profile?.maxVideosPerPrompt) ? profile.maxVideosPerPrompt
    : !isAutoOrBlank(mmVidVal) ? mmVidVal
    : null;
  const maxVideosPerPrompt = normalizeMaxVideosPerPrompt(rawMaxVid, recVideo.maxVideos);
  const rawVideoFps = !isAutoOrBlank(arg(a, "--video-fps")) ? arg(a, "--video-fps")
    : !isAutoOrBlank(profile?.videoFps) ? profile.videoFps
    : null;
  const videoFps = normalizeVideoFps(rawVideoFps, recVideo.videoFps);
  const rawVideoMaxFrames = !isAutoOrBlank(arg(a, "--video-max-frames")) ? arg(a, "--video-max-frames")
    : !isAutoOrBlank(profile?.videoMaxFrames) ? profile.videoMaxFrames
    : null;
  const videoMaxFrames = normalizeVideoMaxFrames(rawVideoMaxFrames, recVideo.videoMaxFrames);
  return {weight, method, kv: kv === "fp8_e4m3" ? "fp8" : kv,
    tp, dp, ep, dcp,
    seqs, context: tokenCount(arg(a, "--max-model-len")),
    batch: Number(arg(a, "--max-num-batched-tokens")),
    threshold: Number(arg(a, "--long-prefill-token-threshold", 0)),
    draftTokens: Number(spec?.num_speculative_tokens ?? 0),
    draftModel: spec?.model === "${DRAFT_MODEL}" ? profile.defaultDraftModel : spec?.model,
    cache, cpuGiB: size == null ? null : Number(size),
    ssdCacheDir, ssdCacheMaxGb, pleRamMode, prefillChunkMode, visionResidencyMode, imageEmbedCacheMb,
    maxImagesPerPrompt, maxVideosPerPrompt, videoFps, videoMaxFrames,
    denseQuant: normalizeDenseQuant(profile?.denseQuant ?? profile?.env?.SM75_DENSE_QUANT),
    lmHeadQuant: normalizeLmHeadQuant(profile?.lmHeadQuant ?? profile?.env?.SM75_LM_HEAD_QUANT),
    engineRuntime: normalizeEngineRuntime(profile?.engineRuntime)};
}

function sourceId(c, r) {
  if (c.model === "muse_glimmer") return c.id;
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
  let batch = Number(selection.batch ?? r.batch);
  let threshold = Number(selection.threshold ?? r.threshold);
  // Hard Safety Guard: Muse-Glimmer SWA-2048 ring safety!
  // Always lock prefillChunkMode='locked_2048' and ignore 12K/5K/auto overrides.
  // Allow untouched legacy JSON template batch=4096 round-trip only when no 12K/5K/auto override was requested;
  // adapter launch plan always clamps Muse --max-num-batched-tokens <= 2048.
  if (c.model === "muse_glimmer") {
    const rawChunkSel = String(selection.prefillChunkMode ?? "").trim().toLowerCase();
    const overrideRequested = rawChunkSel !== "" && rawChunkSel !== "locked_2048";
    const isLegacy4096RoundTrip = !overrideRequested && Number(selection.batch) === 4096;
    if (!isLegacy4096RoundTrip && (selection.batch == null || overrideRequested || batch > 2048)) {
      batch = 2048;
    }
    threshold = Math.min(threshold, batch);
  }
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
  if (c.model === "qwen4") {
    if (selection.p2pDma !== undefined && selection.p2pDma !== "") env.SM75_ENABLE_P2P_DMA = String(selection.p2pDma);
    else if (env.SM75_ENABLE_P2P_DMA === undefined || env.SM75_ENABLE_P2P_DMA === "") env.SM75_ENABLE_P2P_DMA = "auto";
    if (selection.prefillWsMb !== undefined && selection.prefillWsMb !== "") env.SM75_PREFILL_WS_MB = String(selection.prefillWsMb);
    else if (env.SM75_PREFILL_WS_MB === undefined || env.SM75_PREFILL_WS_MB === "") env.SM75_PREFILL_WS_MB = "auto";
  } else if (c.model === "muse_glimmer") {
    if (selection.visionResidencyMode !== undefined && selection.visionResidencyMode !== "") {
      env.SM75_VISION = visionResidencyModeToEnv(selection.visionResidencyMode);
    } else if (selection.vision !== undefined && selection.vision !== "") {
      env.SM75_VISION = String(selection.vision);
    } else if (env.SM75_VISION === undefined || env.SM75_VISION === "") {
      env.SM75_VISION = "ephemeral";
    }
    if (env.SM75_ENABLE_P2P_DMA === undefined || env.SM75_ENABLE_P2P_DMA === "") env.SM75_ENABLE_P2P_DMA = "auto";
  }
  // Control 1: L3 V5 SSD prefix cache (empty dir = off).
  if (r.ssdCacheDir) {
    profile.ssdCacheDir = r.ssdCacheDir;
    profile.ssdCacheMaxGb = r.ssdCacheMaxGb;
    env.SM75_SSD_CACHE_DIR = r.ssdCacheDir;
    put(a, "--ssd-cache-dir", r.ssdCacheDir);
    put(a, "--ssd-cache-max-gb", r.ssdCacheMaxGb);
  } else {
    delete profile.ssdCacheDir;
    delete profile.ssdCacheMaxGb;
    delete env.SM75_SSD_CACHE_DIR;
    put(a, "--ssd-cache-dir", null);
    put(a, "--ssd-cache-max-gb", null);
  }
  // Control 2: PLE residency mode (disk -> mmap in qwen4_full.rs).
  if (r.pleRamMode !== "auto") {
    profile.pleRamMode = r.pleRamMode;
    env.SM75_PLE_RAM_MODE = pleRamModeToEnv(r.pleRamMode);
  } else {
    delete profile.pleRamMode;
    if (c.model === "qwen4") {
      env.SM75_PLE_RAM_MODE = "auto";
    } else {
      delete env.SM75_PLE_RAM_MODE;
    }
  }
  // Control 3: Prefill chunk preset (Muse ALWAYS locked_2048).
  if (c.model === "muse_glimmer") {
    profile.prefillChunkMode = "locked_2048";
    delete env.SM75_PREFILL_CHUNK_12K;
    put(a, "--prefill-chunk-12k", null);
  } else if (r.prefillChunkMode !== "auto") {
    profile.prefillChunkMode = r.prefillChunkMode;
    env.SM75_PREFILL_CHUNK_12K = prefillChunkModeToFlag(r.prefillChunkMode);
    put(a, "--prefill-chunk-12k", prefillChunkModeToFlag(r.prefillChunkMode));
  } else {
    delete profile.prefillChunkMode;
    delete env.SM75_PREFILL_CHUNK_12K;
    put(a, "--prefill-chunk-12k", null);
  }
  // Control 4: Unified vision residency & 2G image embed cache.
  if (selection.disableVision === true) {
    profile.visionResidencyMode = "off";
    profile.disableVision = true;
    env.SM75_VISION = "0";
  } else if (selection.visionResidencyMode !== undefined && selection.visionResidencyMode !== "") {
    const vm = normalizeVisionResidencyMode(selection.visionResidencyMode);
    if (vm === "off") {
      profile.visionResidencyMode = "off";
      profile.disableVision = true;
      env.SM75_VISION = "0";
    } else if (vm === "resident") {
      profile.visionResidencyMode = "resident";
      delete profile.disableVision;
      env.SM75_VISION = "resident";
    } else {
      delete profile.disableVision;
      if (c.model === "muse_glimmer") {
        profile.visionResidencyMode = "ephemeral";
        env.SM75_VISION = "ephemeral";
      } else {
        delete profile.visionResidencyMode;
        delete env.SM75_VISION;
      }
    }
  }
  if (selection.imageEmbedCacheMb !== undefined && r.imageEmbedCacheMb !== DEFAULT_IMAGE_EMBED_CACHE_MB) {
    profile.imageEmbedCacheMb = r.imageEmbedCacheMb;
    env.SM75_IMAGE_EMBED_CACHE_MB = String(r.imageEmbedCacheMb);
    put(a, "--image-embed-cache-mb", r.imageEmbedCacheMb);
  } else {
    delete profile.imageEmbedCacheMb;
    delete env.SM75_IMAGE_EMBED_CACHE_MB;
    put(a, "--image-embed-cache-mb", null);
  }
  const recMaxImages = recommendedMaxImagesPerPrompt(c.model, { tp: r.tp, vramTier: r.vramTier, seqs: r.seqs, weight: r.weight });
  const recVideo = recommendedVideoConfig(c.model, { tp: r.tp, vramTier: r.vramTier, seqs: r.seqs, weight: r.weight });
  put(a, "--max-images-per-prompt", r.maxImagesPerPrompt);
  if (r.maxVideosPerPrompt > 0) {
    put(a, "--max-videos-per-prompt", r.maxVideosPerPrompt);
    put(a, "--video-fps", r.videoFps);
    put(a, "--video-max-frames", r.videoMaxFrames);
  } else {
    put(a, "--max-videos-per-prompt", null);
    put(a, "--video-fps", null);
    put(a, "--video-max-frames", null);
  }
  put(a, "--limit-mm-per-prompt", JSON.stringify({ image: r.maxImagesPerPrompt, video: r.maxVideosPerPrompt, audio: 0 }));
  if (!isAutoOrBlank(selection.maxImagesPerPrompt) && r.maxImagesPerPrompt !== recMaxImages) {
    profile.maxImagesPerPrompt = r.maxImagesPerPrompt;
  } else {
    delete profile.maxImagesPerPrompt;
  }
  if (!isAutoOrBlank(selection.maxVideosPerPrompt) && r.maxVideosPerPrompt !== recVideo.maxVideos) {
    profile.maxVideosPerPrompt = r.maxVideosPerPrompt;
  } else {
    delete profile.maxVideosPerPrompt;
  }
  if (!isAutoOrBlank(selection.videoFps) && r.videoFps !== recVideo.videoFps) {
    profile.videoFps = r.videoFps;
  } else {
    delete profile.videoFps;
  }
  if (!isAutoOrBlank(selection.videoMaxFrames) && r.videoMaxFrames !== recVideo.videoMaxFrames) {
    profile.videoMaxFrames = r.videoMaxFrames;
  } else {
    delete profile.videoMaxFrames;
  }
  for (const k of Object.keys(env)) {
    if (FORBIDDEN_AR_ENV_RE.test(k)) delete env[k];
  }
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
    if (c.model === "muse_glimmer") env.SM75_SPEC_ADAPTIVE = "0";
  } else {
    const spec = parseObject(arg(a, "--speculative-config"), "--speculative-config");
    if (!spec) throw Error("基础模板缺少推测解码参数");
    spec.num_speculative_tokens = Number(selection.draftTokens ?? r.draftTokens);
    if (c.model === "muse_glimmer") {
      spec.method = "dflash2";
      spec.enable_adaptive_verification = selection.specAdaptive ?? spec.enable_adaptive_verification ?? true;
      env.SM75_SPEC_ADAPTIVE = spec.enable_adaptive_verification === false ? "0" : "1";
    }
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
  const isMuse = c.model === "muse_glimmer";
  if (profile.modelFamily && profile.modelFamily !== c.modelFamily)
    throw Error("卡片与模型家族不一致");
  // Respect custom mount points. Only reject names which unambiguously
  // identify one of the other packaged checkpoints.
  const path = a[0] === "${MODEL}" ? profile.defaultModel : a[0];
  const modelName = /(?:^|\/)(Qwen4-35B-A3B|Qwen3\.8-27B)-(FP8|NVFP4)\/?$/i.exec(path);
  if (modelName && (isMuse || q4 !== /^qwen4/i.test(modelName[1]) || modelName[2].toLowerCase() !== s.weight))
    throw Error("模型路径与卡片的模型或权重格式不一致");
  const museName = /(?:^|\/)Muse-Glimmer-1\.5-30B(?:-(NVFP4|FP8|INT4|BF16))?\/?$/i.exec(path);
  if (museName && (!isMuse || (museName[1] && museName[1].toLowerCase() !== s.weight)))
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
  const museAllowedDcp = [1];
  const q38AllowedDcp = tp === 1 ? [1] : tp <= 4 ? [1, 2] : [1, 2, 4];
  if (pcp !== 1 || (isMuse && !museAllowedDcp.includes(dcp)) || (!q4 && !isMuse && !q38AllowedDcp.includes(dcp)) || (q4 && dcp > Math.max(1, tp / 2)))
    throw Error(isMuse
      ? "Muse-Glimmer 需要 PCP1 且 DCP=1"
      : q4
        ? "Qwen4 不允许 TP1/TP2+DCP2 或 TP4+DCP4（DCP 须满足 dcp ≤ max(1, TP/2)）"
        : "Qwen3.8 需要 PCP1（TP1 须 DCP=1，TP2/4 可选 1 或 2，TP8 可选 1、2 或 4）");
  if (q4 && s.weight === "fp8" && tp >= 8 && s.ep === 1)
    throw Error("Qwen4-FP8 在 TP8 下不支持 EP=1，请使用 EP=4 或 EP=8");
  if (!q4 && (s.ep > 1 || a.includes("--enable-expert-parallel")))
    throw Error(isMuse ? "Muse-Glimmer-1.5-30B 为稠密模型，不支持专家并行（EP > 1）" : "Qwen3.8 为稠密模型，不支持专家并行（EP > 1）");
  if (tp >= 8 && String(profile.env?.NCCL_P2P_LEVEL || "").toUpperCase() === "PIX")
    throw Error("8 卡下禁止设置 NCCL_P2P_LEVEL=PIX（大包劣化 3.9×），请改为 SYS");
  if (!(util > 0 && util <= 1)) throw Error("显存利用率应大于 0 且不超过 1");
  if (!Number.isSafeInteger(s.batch) || s.batch < s.seqs || !Number.isSafeInteger(s.threshold)
      || s.threshold < 0 || s.threshold > s.batch)
    throw Error("批预算须覆盖并发数，长预填充阈值应在 0 和批预算之间");
  if (s.context !== -1 && (!Number.isSafeInteger(s.context) || s.context <= 0 || ((q4 || isMuse) && s.context > 1048576)))
    throw Error("上下文长度无效或超出模型上限");
  const env = profile.env || {};
  const layout = q4 ? "BLNHC" : isMuse ? null : "LBNHC";
  if (layout && env.VLLM_KV_CACHE_LAYOUT && env.VLLM_KV_CACHE_LAYOUT !== layout)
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
      if (isMuse || spec.method !== (q4 ? "mtp" : "qwen3_5_mtp") ||
          ["model", "attention_backend", "draft_sample_method", "kv_cache_dtype"].some(k => Object.hasOwn(spec, k)))
        throw Error("内置 MTP 方法与模型不匹配或残留外部草稿参数");
    } else {
      const validSpecMethod = isMuse
        ? (spec.method === "dflash" || spec.method === "dflash2")
        : (spec.method === s.method);
      if (!validSpecMethod || typeof s.draftModel !== "string" || !s.draftModel.trim())
        throw Error("外部推测解码需要草稿模型路径");
      const draft = /(?:^|\/)(Qwen4-35B-A3B|Qwen3\.8-27B)-(DFlash2|DSpark)\/?$/i.exec(s.draftModel);
      if (draft && (isMuse || q4 !== /^qwen4/i.test(draft[1]) || (s.method === "dflash") !== /^dflash/i.test(draft[2])))
        throw Error("草稿路径与模型家族或推测解码方法不一致");
      const museDraft = /(?:^|\/)Muse-Glimmer-1\.5-30B-(?:NVFP4-)?assistant\/?$/i.exec(s.draftModel);
      if (museDraft && (!isMuse || s.method !== "dflash"))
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
  const validNvfp4Kv = (q4 && tp >= 2 && dcp <= Math.max(1, tp / 2)
    && pcp === 1 && pp === 1 && ["half", "float16"].includes(arg(a, "--dtype")))
    || (isMuse && museAllowedDcp.includes(dcp) && pcp === 1 && pp === 1 && ["half", "float16"].includes(arg(a, "--dtype")));
  if (s.kv === "nvfp4") {
    if (!validNvfp4Kv)
      throw Error(isMuse
        ? "Muse-Glimmer NVFP4 全局 KV 需要合法并行拓扑（PCP1/PP1/FP16）"
        : "NVFP4 主 KV 需要 Qwen4 TP2/DCP1、TP4/DCP≤2 或 TP8/DCP≤4、PCP1、PP1 和 FP16");
    if (q4 && ![null, "[]"].includes(arg(a, "--kv-cache-dtype-skip-layers")))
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
  const modelKey = detectModelKey(profile);
  const isQwen4 = modelKey === "qwen4";
  const isQwen38 = modelKey === "qwen38";
  const isMuse = modelKey === "muse_glimmer";
  const tp = Math.max(1, Number(arg(a, "--tensor-parallel-size", "4")) || 4);
  const dp = Math.max(1, Number(arg(a, "--data-parallel-size", "1")) || 1);
  const manual = profile.cardEditor?.manual || {};

  // 1. Unified SM75 engine profile & multi-GPU PCIe-IPC / NCCL defaults
  if (!env.VLLM_SM75_PROFILE) env.VLLM_SM75_PROFILE = "auto";
  if (env.VLLM_SM75_PROFILE === "auto") delete env.VLLM_SM75_QSA_FLASHINFER_PREFILL;
  if (env.VLLM_USE_FLASHINFER_SAMPLER === undefined) env.VLLM_USE_FLASHINFER_SAMPLER = "0";
  if (env.VLLM_WORKER_MULTIPROC_METHOD === undefined) env.VLLM_WORKER_MULTIPROC_METHOD = "spawn";
  if (isQwen4) {
    if (env.SM75_ENABLE_P2P_DMA === undefined || env.SM75_ENABLE_P2P_DMA === "") env.SM75_ENABLE_P2P_DMA = "auto";
    if (env.SM75_PREFILL_WS_MB === undefined || env.SM75_PREFILL_WS_MB === "") env.SM75_PREFILL_WS_MB = "auto";
  }
  if (isMuse) {
    if (!profile.modelFamily) profile.modelFamily = "muse_glimmer";
    if (profile.disableVision !== true && (env.SM75_VISION === undefined || env.SM75_VISION === "")) {
      env.SM75_VISION = "ephemeral";
    }
    if (env.SM75_ENABLE_P2P_DMA === undefined || env.SM75_ENABLE_P2P_DMA === "") env.SM75_ENABLE_P2P_DMA = "auto";
  }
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
  } else if (isMuse) {
    if (!arg(a, "--decode-context-parallel-size")) {
      put(a, "--decode-context-parallel-size", defaultDcpFor("muse_glimmer", tp));
    }
    if (!arg(a, "--prefill-context-parallel-size")) put(a, "--prefill-context-parallel-size", 1);
    if (!arg(a, "--expert-parallel-size")) put(a, "--expert-parallel-size", 1);
  }

  // 3b. Optimal SM75 batching, long-prefill threshold & GPU utilization defaults
  if (isQwen4 || isQwen38 || isMuse) {
    const seqs = Math.max(1, Number(arg(a, "--max-num-seqs", "1")) || 1);
    const kv = String(arg(a, "--kv-cache-dtype", "fp8")).toLowerCase();
    const optBatch = isMuse
      ? 2048
      : tp >= 8
        ? (isQwen4 ? (kv === "nvfp4" ? 10240 : 9216) : 8192)
        : (isQwen4 ? 5120 : 4096);
    const optThreshold = seqs <= 1
      ? 0
      : isMuse
        ? 2048
        : tp >= 8
          ? (isQwen4 ? 2560 : 2048)
          : (isQwen4 ? (seqs === 2 ? 2560 : 1920) : 2048);
    const curBatch = Number(arg(a, "--max-num-batched-tokens", "0")) || 0;
    const hasExplicitThreshold = locate(a, "--long-prefill-token-threshold") !== null;
    const curThreshold = hasExplicitThreshold ? Number(arg(a, "--long-prefill-token-threshold", "0")) : null;
    if (isMuse) {
      profile.prefillChunkMode = "locked_2048";
      delete env.SM75_PREFILL_CHUNK_12K;
      if (!curBatch || curBatch > 2048) {
        put(a, "--max-num-batched-tokens", 2048);
      }
      if (hasExplicitThreshold && curThreshold > 2048) {
        put(a, "--long-prefill-token-threshold", 2048);
      }
    } else if (!curBatch || (upgradeDefaults && [4096, 5120, 5376, 8192, 9216, 10240].includes(curBatch))) {
      put(a, "--max-num-batched-tokens", optBatch);
    }
    if (!hasExplicitThreshold) {
      put(a, "--long-prefill-token-threshold", optThreshold);
    } else if (!isMuse && upgradeDefaults && curThreshold !== 0 && [1280, 1920, 2048, 2560].includes(curThreshold)) {
      put(a, "--long-prefill-token-threshold", optThreshold);
    }
    if (!arg(a, "--gpu-memory-utilization")) {
      put(a, "--gpu-memory-utilization", "0.91");
    }
  }
  for (const k of Object.keys(env)) {
    if (FORBIDDEN_AR_ENV_RE.test(k)) delete env[k];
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

  // 7. Upgrade legacy 8/16 image cap in --limit-mm-per-prompt on non-Muse Qwen4/3.8 cards
  // without clobbering intentional user overrides (`maxImagesPerPrompt` or `--max-images-per-prompt`).
  if (upgradeDefaults && !isMuse && (isQwen4 || isQwen38)) {
    const hasExplicitMaxImages =
      !isAutoOrBlank(profile.maxImagesPerPrompt) ||
      locate(a, "--max-images-per-prompt") !== null;
    if (!hasExplicitMaxImages) {
      const mmRaw = arg(a, "--limit-mm-per-prompt");
      if (mmRaw) {
        try {
          const mm = parseObject(mmRaw, "--limit-mm-per-prompt");
          if (mm && (mm.image === 8 || mm.image === 16)) {
            const seqs = Math.max(1, Number(arg(a, "--max-num-seqs", "1")) || 1);
            mm.image = recommendedMaxImagesPerPrompt(modelKey, { tp, vramTier: "16g", seqs });
            put(a, "--limit-mm-per-prompt", JSON.stringify(mm));
          }
        } catch {}
      }
    }
  }
  return profile;
}
