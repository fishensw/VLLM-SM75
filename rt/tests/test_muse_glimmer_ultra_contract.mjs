// SPDX-License-Identifier: Apache-2.0
// Ultra Workbench Contract & Unit Test Suite for Muse-Glimmer-1.5-30B-NVFP4
// and Track I lossless 10K+ Prefill (`v0.2.1.0`, Contract C-008 / Task T1B-H4).
// Zero external dependencies: Node.js built-ins only.

import {describe, test} from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {fileURLToPath, pathToFileURL} from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, "..", "..");
const ULTRA_ROOT = path.join(REPO_ROOT, "rt", "ultra");
const CONSOLE_DIR = path.join(ULTRA_ROOT, "workbench", "console");
const PUBLIC_DIR = path.join(CONSOLE_DIR, "public");
const PROFILES_DIR = path.join(ULTRA_ROOT, "legacy-profiles");
const GENERATED_PROFILES_DIR = path.join(ULTRA_ROOT, "workbench", "profiles");
const DOCKERFILE_ULTRA = path.join(REPO_ROOT, "rt", "docker", "Dockerfile.rt-ultra");

const ROOT_ADAPTER_PATH = path.join(ULTRA_ROOT, "dual_engine_adapter.mjs");
const CONSOLE_ADAPTER_PATH = path.join(CONSOLE_DIR, "dual_engine_adapter.mjs");
const CARD_RULES_PATH = path.join(PUBLIC_DIR, "card-rules.mjs");
const CARD_STORE_PATH = path.join(CONSOLE_DIR, "card-store.mjs");
const CHAT_CONFIG_PATH = path.join(CONSOLE_DIR, "chat-config.mjs");
const MODEL_LAUNCH_PATH = path.join(CONSOLE_DIR, "model-launch.mjs");
const BENCHLOCAL_CONTRACT_PATH = path.join(CONSOLE_DIR, "benchlocal-contract.mjs");
const VERIFY_BUNDLES_PATH = path.join(CONSOLE_DIR, "verify-client-bundles.mjs");

const MUSE_LONG_ID = "muse-glimmer-1.5-30b-long";
const MUSE_MULTI_ID = "muse-glimmer-1.5-30b-multi";
const MUSE_MODEL_DEFAULT = "/root/.cache/modelscope/hub/models/meta-models/Muse-Glimmer-1.5-30B-NVFP4";
const MUSE_DRAFT_DEFAULT = "/root/.cache/modelscope/hub/models/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant";
const QWEN4_MODEL_DEFAULT = "/root/.cache/modelscope/hub/models/RadixArk/Qwen4-35B-A3B-NVFP4";
const QWEN4_DRAFT_DEFAULT = "/root/.cache/modelscope/hub/models/RadixArk/Qwen4-35B-A3B-Dflash2";

const EXISTING_CARD_IDS = Object.freeze([
  "qwen4-35b-a3b-long",
  "qwen4-35b-a3b-multi",
  "qwen38-27b-long",
  "qwen38-27b-multi",
]);

const EXISTING_LEGACY_14 = Object.freeze([
  "qwen38-27b-fp8-tp4-dflash2-256k",
  "qwen38-27b-fp8-tp4-dspark-192k",
  "qwen38-27b-fp8-tp4-mtp-256k",
  "qwen38-27b-nvfp4-tp4-dflash2-256k",
  "qwen38-27b-nvfp4-tp4-dspark-256k",
  "qwen38-27b-nvfp4-tp4-mtp-256k",
  "qwen4-35b-a3b-fp8-tp4-dflash2-131k",
  "qwen4-35b-a3b-fp8-tp4-dflash2-256k",
  "qwen4-35b-a3b-fp8-tp4-mtp4-131k",
  "qwen4-35b-a3b-fp8-tp4-mtp4-256k",
  "qwen4-35b-a3b-nvfp4-tp4-dflash2-256k",
  "qwen4-35b-a3b-nvfp4-tp4-dflash2-nvfp4kv-agent",
  "qwen4-35b-a3b-nvfp4-tp4-dflash2-nvfp4kv-long",
  "qwen4-35b-a3b-nvfp4-tp4-mtp4-256k",
]);

const FLAG_ALIASES = new Map([
  ["-tp", "--tensor-parallel-size"],
  ["-dp", "--data-parallel-size"],
  ["-ep", "--expert-parallel-size"],
  ["-dcp", "--decode-context-parallel-size"],
  ["-q", "--quantization"],
]);

const COMPRESSED_AR_PATTERN = /(?:^|[^A-Za-z0-9])(?:[A-Za-z0-9]+[_-])*(?:(?:FP8|INT8)[_-](?:COMPRESS(?:ED)?[_-])?(?:AR|ALL[_-]?REDUCE)|(?:COMPRESS(?:ED)?[_-])?(?:AR|ALL[_-]?REDUCE)[_-](?:FP8|INT8)|COMPRESS(?:ED)?[_-](?:AR|ALL[_-]?REDUCE)|(?:FP8|INT8)ALL[_-]?REDUCE|ALL[_-]?REDUCE(?:FP8|INT8))(?:[_-][A-Za-z0-9]+)*(?:$|[^A-Za-z0-9])/i;
const FORBIDDEN_LEGACY_DOCKER_TOKEN = ["docker", "v0.1.8"].join("/");

function sha256Hex(buffer) {
  return crypto.createHash("sha256").update(buffer).digest("hex");
}

function assertPureLf(filePath) {
  const buf = fs.readFileSync(filePath);
  const crCount = buf.reduce((acc, b) => acc + (b === 0x0d ? 1 : 0), 0);
  assert.equal(crCount, 0, `${filePath} must be pure LF (found ${crCount} CR bytes)`);
  return buf;
}

function readArg(args, flag, fallback = null) {
  if (!Array.isArray(args)) return fallback;
  let found = fallback;
  for (let i = 0; i < args.length; i++) {
    const token = String(args[i]);
    const eq = token.indexOf("=");
    const rawFlag = (eq >= 0 ? token.slice(0, eq) : token).replaceAll("_", "-");
    const canon = FLAG_ALIASES.get(rawFlag) ?? rawFlag;
    if (canon !== flag) continue;
    found = eq >= 0 ? token.slice(eq + 1) : args[i + 1];
  }
  return found;
}

function parseJsonArg(args, flag) {
  const raw = readArg(args, flag, null);
  if (raw == null) return null;
  if (typeof raw !== "string") return raw;
  return JSON.parse(raw);
}

function expandTemplate(raw) {
  return {
    ...raw,
    args: (raw.args || []).map((tok) =>
      String(tok)
        .replaceAll("${MODEL}", raw.defaultModel || "")
        .replaceAll("${DRAFT_MODEL}", raw.defaultDraftModel || ""),
    ),
  };
}

function loadAllTemplates() {
  return fs
    .readdirSync(PROFILES_DIR)
    .filter((name) => name.endsWith(".json"))
    .sort()
    .map((name) => expandTemplate(JSON.parse(fs.readFileSync(path.join(PROFILES_DIR, name), "utf8"))));
}

function importAbs(filePath) {
  return import(pathToFileURL(filePath).href);
}

function assertNoCompressedAr(record, label) {
  const env = record?.env || {};
  for (const [key, val] of Object.entries(env)) {
    assert.ok(
      !COMPRESSED_AR_PATTERN.test(key),
      `${label}: forbidden compressed AllReduce env key detected: ${key}`,
    );
    assert.ok(
      !COMPRESSED_AR_PATTERN.test(String(val ?? "")),
      `${label}: forbidden compressed AllReduce env value detected for ${key}: ${val}`,
    );
  }
  for (const tok of record?.args || []) {
    assert.ok(
      !COMPRESSED_AR_PATTERN.test(String(tok)),
      `${label}: forbidden compressed AllReduce CLI arg detected: ${tok}`,
    );
  }
}

function walkFiles(dir, exts, out = []) {
  if (!fs.existsSync(dir)) return out;
  for (const entry of fs.readdirSync(dir, {withFileTypes: true})) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === "node_modules" || entry.name === ".git") continue;
      walkFiles(full, exts, out);
    } else if (exts.some((ext) => entry.name.endsWith(ext))) {
      out.push(full);
    }
  }
  return out;
}

function makeTempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function writeJson(filePath, value) {
  fs.mkdirSync(path.dirname(filePath), {recursive: true});
  fs.writeFileSync(filePath, JSON.stringify(value, null, 2) + "\n", "utf8");
}

function syntheticMuseProfile(overrides = {}) {
  const {env: envOverrides, args: argsOverride, ...rest} = overrides;
  return {
    id: MUSE_LONG_ID,
    name: "Muse-Glimmer-1.5-30B-NVFP4 · 长上下文",
    modelFamily: "muse_glimmer",
    format: "nvfp4",
    engineRuntime: "sm75-rt",
    port: 8000,
    args: argsOverride ?? [
      MUSE_MODEL_DEFAULT,
      "--host", "0.0.0.0",
      "--port", "8000",
      "--served-model-name", "Muse-Glimmer-1.5-30B-NVFP4",
      "--dtype", "half",
      "--tensor-parallel-size", "4",
      "--data-parallel-size", "1",
      "--decode-context-parallel-size", "1",
      "--prefill-context-parallel-size", "1",
      "--kv-cache-dtype", "fp8",
      "--max-model-len", "1048576",
      "--max-num-seqs", "1",
      "--max-num-batched-tokens", "4096",
      "--long-prefill-token-threshold", "0",
      "--gpu-memory-utilization", "0.91",
      "--kv-offloading-backend", "native",
      "--kv-offloading-size", "16",
      "--tool-call-parser", "muse_glimmer",
      "--reasoning-parser", "muse_glimmer",
      "--override-generation-config", JSON.stringify({temperature: 1.0, top_p: 0.95, top_k: 64}),
      "--speculative-config", JSON.stringify({
        method: "dflash",
        num_speculative_tokens: 15,
        model: MUSE_DRAFT_DEFAULT,
        attention_backend: "TRITON_ATTN",
        kv_cache_dtype: "float16",
        draft_sample_method: "greedy",
      }),
    ],
    env: {
      CUDA_VISIBLE_DEVICES: "0,1,2,3",
      NCCL_P2P_LEVEL: "SYS",
      NCCL_IB_DISABLE: "1",
      NCCL_SOCKET_IFNAME: "=lo",
      ...envOverrides,
    },
    ...rest,
  };
}

function syntheticQwen4Profile(envOverrides = {}) {
  return {
    id: "qwen4-35b-a3b-multi",
    name: "Qwen4-35B-A3B-NVFP4 · 多并发",
    modelFamily: "qwen4_exp",
    format: "nvfp4",
    engineRuntime: "sm75-rt",
    port: 8000,
    args: [
      QWEN4_MODEL_DEFAULT,
      "--host", "0.0.0.0",
      "--port", "8000",
      "--served-model-name", "Qwen4-35B-A3B-NVFP4",
      "--dtype", "half",
      "--tensor-parallel-size", "4",
      "--data-parallel-size", "1",
      "--expert-parallel-size", "4",
      "--decode-context-parallel-size", "2",
      "--prefill-context-parallel-size", "1",
      "--kv-cache-dtype", "nvfp4",
      "--max-model-len", "-1",
      "--max-num-seqs", "4",
      "--max-num-batched-tokens", "5120",
      "--long-prefill-token-threshold", "1920",
      "--gpu-memory-utilization", "0.91",
      "--kv-offloading-backend", "native",
      "--kv-offloading-size", "16",
      "--tool-call-parser", "qwen4",
      "--reasoning-parser", "qwen4",
      "--speculative-config", JSON.stringify({
        method: "dflash",
        num_speculative_tokens: 7,
        model: QWEN4_DRAFT_DEFAULT,
        attention_backend: "TRITON_ATTN",
        kv_cache_dtype: "float16",
        draft_sample_method: "greedy",
      }),
    ],
    env: {
      CUDA_VISIBLE_DEVICES: "0,1,2,3",
      NCCL_P2P_LEVEL: "SYS",
      NCCL_IB_DISABLE: "1",
      NCCL_SOCKET_IFNAME: "=lo",
      NCCL_BUFFSIZE: "4194304",
      SM75_ENABLE_P2P_DMA: "auto",
      SM75_PREFILL_WS_MB: "auto",
      ...envOverrides,
    },
  };
}

// =============================================================================
// Test 1: Dual-copy SHA-256 byte-for-byte parity & pure LF
// =============================================================================
describe("Test 1: dual_engine_adapter.mjs byte-for-byte parity", () => {
  test("both adapter copies exist, are pure LF, and share identical SHA-256", () => {
    assert.ok(fs.existsSync(ROOT_ADAPTER_PATH), `Missing ${ROOT_ADAPTER_PATH}`);
    assert.ok(fs.existsSync(CONSOLE_ADAPTER_PATH), `Missing ${CONSOLE_ADAPTER_PATH}`);
    const rootBuf = assertPureLf(ROOT_ADAPTER_PATH);
    const consoleBuf = assertPureLf(CONSOLE_ADAPTER_PATH);
    const rootHash = sha256Hex(rootBuf);
    const consoleHash = sha256Hex(consoleBuf);
    assert.equal(
      rootHash,
      consoleHash,
      `dual_engine_adapter.mjs SHA-256 mismatch: root=${rootHash} console=${consoleHash}`,
    );
    assert.ok(rootBuf.equals(consoleBuf), "dual_engine_adapter.mjs copies must be byte-identical");
  });
});

// =============================================================================
// Test 2: Built-in Muse legacy profile JSON contract
// =============================================================================
describe("Test 2: built-in Muse-Glimmer template JSON contract", () => {
  const specs = [
    {
      id: MUSE_LONG_ID,
      file: path.join(PROFILES_DIR, `${MUSE_LONG_ID}.json`),
      expectedTp: 4,
      expectedDp: 1,
      expectedKv: ["fp8", "nvfp4"],
      requireDflash: true,
    },
    {
      id: MUSE_MULTI_ID,
      file: path.join(PROFILES_DIR, `${MUSE_MULTI_ID}.json`),
      expectedTp: 2,
      expectedDp: 2,
      expectedKv: ["fp16", "fp8", "nvfp4"],
      requireDflash: false,
    },
  ];

  for (const spec of specs) {
    test(`${spec.id}.json obeys C-008 Muse-Glimmer template contract`, () => {
      assert.ok(fs.existsSync(spec.file), `Missing built-in template ${spec.file}`);
      const buf = assertPureLf(spec.file);
      const tpl = JSON.parse(buf.toString("utf8"));
      assert.equal(tpl.id, spec.id);
      assert.equal(
        tpl.modelFamily,
        "muse_glimmer",
        `${spec.id}: modelFamily must be 'muse_glimmer'`,
      );
      assert.equal(
        String(tpl.format || "").toLowerCase(),
        "nvfp4",
        `${spec.id}: format must be 'nvfp4'`,
      );
      assert.ok(
        tpl.engineRuntime === undefined || tpl.engineRuntime === "sm75-rt",
        `${spec.id}: engineRuntime must be omitted or 'sm75-rt'`,
      );
      assert.ok(!tpl.lmcache?.enabled, `${spec.id}: LMCache must remain disabled`);
      assert.match(String(tpl.defaultModel || ""), /muse[-_]?glimmer/i);
      assert.match(String(tpl.defaultModel || ""), /nvfp4/i);
      assert.ok(Array.isArray(tpl.args) && tpl.args.length > 0, `${spec.id}: args must be non-empty`);
      assert.ok(typeof tpl.args[0] === "string" && tpl.args[0].length > 0);

      // Topology: TP / DP / EP / DCP / CUDA_VISIBLE_DEVICES
      const tp = Number(readArg(tpl.args, "--tensor-parallel-size", "0"));
      const dp = Number(readArg(tpl.args, "--data-parallel-size", "1"));
      const epRaw = readArg(tpl.args, "--expert-parallel-size", null);
      const dcp = Number(readArg(tpl.args, "--decode-context-parallel-size", "1"));
      assert.equal(tp, spec.expectedTp, `${spec.id}: expected TP=${spec.expectedTp}, got ${tp}`);
      assert.equal(dp, spec.expectedDp, `${spec.id}: expected DP=${spec.expectedDp}, got ${dp}`);
      assert.equal(tp * dp, 4, `${spec.id}: default Muse cards target 4xT10 (TP*DP=4)`);
      if (epRaw != null) {
        assert.equal(Number(epRaw), 1, `${spec.id}: dense Muse model must keep EP=1`);
      }
      assert.ok(!tpl.args.includes("--enable-expert-parallel"), `${spec.id}: dense Muse must not enable EP`);
      assert.equal(dcp, 1, `${spec.id}: Muse-Glimmer requires DCP=1, got ${dcp}`);
      if (tpl.env?.CUDA_VISIBLE_DEVICES !== undefined) {
        const gpus = String(tpl.env.CUDA_VISIBLE_DEVICES).split(",").map((s) => s.trim()).filter(Boolean);
        assert.equal(gpus.length, tp * dp, `${spec.id}: CUDA_VISIBLE_DEVICES count must equal TP*DP`);
      }

      // KV cache dtype & context length
      const kv = String(readArg(tpl.args, "--kv-cache-dtype", "")).toLowerCase();
      assert.ok(
        spec.expectedKv.includes(kv),
        `${spec.id}: --kv-cache-dtype '${kv}' must be in ${JSON.stringify(spec.expectedKv)}`,
      );
      const maxLenRaw = String(readArg(tpl.args, "--max-model-len", "")).trim();
      if (maxLenRaw && maxLenRaw !== "-1" && maxLenRaw !== "auto") {
        const maxLen = Number(maxLenRaw);
        assert.ok(
          Number.isSafeInteger(maxLen) && maxLen > 0 && maxLen <= 1048576,
          `${spec.id}: --max-model-len must be -1/auto or 1..1048576, got ${maxLenRaw}`,
        );
      }

      // Ephemeral vision default
      const visionVal = String(tpl.env?.SM75_VISION ?? readArg(tpl.args, "--vision", "")).toLowerCase();
      assert.equal(
        visionVal,
        "ephemeral",
        `${spec.id}: default vision mode must be 'ephemeral' (0 GiB idle VRAM)`,
      );

      // Default sampling contract (T=1.0, top_p=0.95, top_k=64)
      const overrideGen = parseJsonArg(tpl.args, "--override-generation-config");
      const sampling = overrideGen ?? tpl.sampling ?? tpl.generationConfig;
      assert.ok(
        sampling && typeof sampling === "object",
        `${spec.id}: must declare default sampling via --override-generation-config or sampling`,
      );
      assert.equal(Number(sampling.temperature), 1.0, `${spec.id}: temperature must be 1.0`);
      assert.equal(Number(sampling.top_p), 0.95, `${spec.id}: top_p must be 0.95`);
      assert.equal(Number(sampling.top_k), 64, `${spec.id}: top_k must be 64`);

      // DFlash-2 assistant draft config
      const specCfg = parseJsonArg(tpl.args, "--speculative-config");
      const directSpec = String(readArg(tpl.args, "--spec-method", "")).toLowerCase();
      if (spec.requireDflash) {
        const method = String(specCfg?.method || directSpec).toLowerCase();
        assert.ok(
          ["dflash", "dflash2"].includes(method),
          `${spec.id}: long card must default to DFlash-2 speculative decoding, got '${method}'`,
        );
        const draftRef = specCfg?.model || readArg(tpl.args, "--draft-model", "") || tpl.defaultDraftModel;
        assert.ok(draftRef, `${spec.id}: DFlash-2 draft model must be configured`);
        assert.match(String(tpl.defaultDraftModel || draftRef), /assistant|dflash/i);
      } else if (specCfg || directSpec) {
        const method = String(specCfg?.method || directSpec).toLowerCase();
        assert.ok(["dflash", "dflash2", "off", "none"].includes(method), `${spec.id}: unexpected spec method '${method}'`);
      }

      // Parser contract
      for (const flag of ["--tool-call-parser", "--reasoning-parser", "--parser"]) {
        const val = readArg(tpl.args, flag, null);
        if (val != null) {
          assert.equal(String(val).toLowerCase(), "muse_glimmer", `${spec.id}: ${flag} must be muse_glimmer`);
        }
      }

      // Strictly lossless communication
      assertNoCompressedAr(tpl, spec.id);
    });
  }

  test("all 14 existing Qwen4/Qwen3.8 legacy profiles remain intact and valid JSON", () => {
    for (const id of EXISTING_LEGACY_14) {
      const file = path.join(PROFILES_DIR, `${id}.json`);
      assert.ok(fs.existsSync(file), `Existing legacy profile missing: ${id}`);
      const parsed = JSON.parse(fs.readFileSync(file, "utf8"));
      assert.equal(parsed.id, id);
    }
  });
});

// =============================================================================
// Test 3: dual_engine_adapter.mjs behavioral unit tests
// =============================================================================
describe("Test 3: dual_engine_adapter.mjs behavior", () => {
  test("maps Muse-Glimmer to --arch muse_glimmer --parser muse_glimmer, SM75_VISION=ephemeral, and DFlash-2 passthrough", async () => {
    const adapter = await importAbs(ROOT_ADAPTER_PATH);
    assert.equal(typeof adapter.buildSm75RtLaunchPlan, "function");
    assert.equal(typeof adapter.validateDualEngineProfile, "function");
    assert.equal(typeof adapter.apiKeyHashHeader, "function");
    assert.equal(typeof adapter.tagBenchmarkMetadata, "function");

    const muse = syntheticMuseProfile();
    assert.equal(adapter.validateDualEngineProfile(muse, {tp: 4, dp: 1}), null);
    assert.equal(adapter.validateDualEngineProfile(muse, {tp: 2, dp: 2}), null);
    assert.equal(adapter.validateDualEngineProfile(muse, {tp: 2, dp: 1}), null);
    assert.equal(adapter.validateDualEngineProfile(muse, {tp: 8, dp: 1}), null);
    assert.ok(adapter.validateDualEngineProfile(muse, {tp: 8, dp: 2}));
    assert.ok(adapter.validateDualEngineProfile(muse, {cache: "lmcache"}));
    assert.ok(adapter.validateDualEngineProfile(muse, {engineRuntime: "vllm"}));

    const plan = adapter.buildSm75RtLaunchPlan(muse, {
      bin: "/usr/local/bin/sm75-rt",
      apiKey: "secret-test-key-123",
    });
    assert.equal(plan.engineRuntime, "sm75-rt");
    assert.equal(readArg(plan.args, "--arch"), "muse_glimmer");
    assert.equal(readArg(plan.args, "--parser"), "muse_glimmer");
    assert.equal(readArg(plan.args, "--quant"), "nvfp4");
    assert.equal(readArg(plan.args, "--ep"), "1");
    const museSpecMethod = readArg(plan.args, "--speculative-method") ?? readArg(plan.args, "--spec-method");
    const museDraftModel = readArg(plan.args, "--speculative-draft-model") ?? readArg(plan.args, "--draft-model");
    const museSpecTokens = readArg(plan.args, "--num-speculative-tokens") ?? readArg(plan.args, "--num-spec-tokens");
    assert.equal(museSpecMethod, "dflash2");
    assert.equal(museDraftModel, MUSE_DRAFT_DEFAULT);
    assert.equal(museSpecTokens, "15");
    assert.equal(readArg(plan.args, "--max-model-len"), "1048576");
    assert.equal(readArg(plan.args, "--vision"), null);
    assert.equal(plan.env.SM75_VISION, "ephemeral");
    assert.equal(plan.metadata.arch, "muse_glimmer");
    assert.equal(plan.metadata.visionEnabled, true);
    assert.equal(plan.env.VLLM_API_KEY, "secret-test-key-123");
    assert.ok(!plan.args.some((a) => String(a).includes("secret-test-key-123")), "API key must stay out of argv");
    assertNoCompressedAr(plan, "muse-default-plan");

    // Path-based arch detection when modelFamily is omitted
    const pathOnlyMuse = syntheticMuseProfile();
    delete pathOnlyMuse.modelFamily;
    const pathPlan = adapter.buildSm75RtLaunchPlan(pathOnlyMuse, {bin: "/usr/local/bin/sm75-rt"});
    assert.equal(readArg(pathPlan.args, "--arch"), "muse_glimmer");
    assert.equal(readArg(pathPlan.args, "--parser"), "muse_glimmer");
    assert.equal(pathPlan.env.SM75_VISION, "ephemeral");

    // Explicit vision off overrides ephemeral default
    const visOffMuse = syntheticMuseProfile({env: {SM75_VISION: "0"}});
    const visOffPlan = adapter.buildSm75RtLaunchPlan(visOffMuse, {bin: "/usr/local/bin/sm75-rt"});
    assert.equal(readArg(visOffPlan.args, "--vision"), "off");
    assert.equal(visOffPlan.env.SM75_VISION, "0");
    assert.equal(visOffPlan.metadata.visionEnabled, false);

    // Real packaged Muse templates translate cleanly
    for (const id of [MUSE_LONG_ID, MUSE_MULTI_ID]) {
      const tplFile = path.join(PROFILES_DIR, `${id}.json`);
      assert.ok(fs.existsSync(tplFile), `Missing ${tplFile} for adapter launch test`);
      const tpl = expandTemplate(JSON.parse(fs.readFileSync(tplFile, "utf8")));
      const tplPlan = adapter.buildSm75RtLaunchPlan(tpl, {bin: "/usr/local/bin/sm75-rt"});
      assert.equal(readArg(tplPlan.args, "--arch"), "muse_glimmer");
      assert.equal(readArg(tplPlan.args, "--parser"), "muse_glimmer");
      assert.equal(readArg(tplPlan.args, "--ep"), "1");
      assert.equal(tplPlan.env.SM75_VISION, "ephemeral");
      assertNoCompressedAr(tplPlan, id);
    }

    // Spec auth hash & benchmark tagging
    const hashHeader = adapter.apiKeyHashHeader("abc");
    assert.equal(
      hashHeader["x-api-key-hash"],
      crypto.createHash("sha256").update("abc").digest("hex"),
    );
    const tagged = adapter.tagBenchmarkMetadata({score: 99}, {specMethod: "dflash2"});
    assert.equal(tagged.engineRuntime, "sm75-rt");
    assert.equal(tagged.snapshot.runtimeMeta.specMethod, "dflash2");
  });

  test("forwards Qwen4 lossless communication env vars and blocks all FP8/INT8 compressed AR env vars", async () => {
    const adapter = await importAbs(ROOT_ADAPTER_PATH);
    const q4 = syntheticQwen4Profile({
      SM75_COMPRESS_AR: "fp8",
      SM75_FP8_ALLREDUCE: "1",
      VLLM_ALLREDUCE_FP8: "1",
      SM75_INT8_AR: "1",
      NCCL_ALLREDUCE_INT8: "1",
      LD_PRELOAD: "/tmp/should-not-forward.so",
    });
    const plan = adapter.buildSm75RtLaunchPlan(q4, {bin: "/usr/local/bin/sm75-rt"});
    assert.equal(readArg(plan.args, "--arch"), "qwen4");
    assert.equal(readArg(plan.args, "--parser"), "qwen4");
    assert.equal(readArg(plan.args, "--spec-method"), "dflash2");
    assert.equal(readArg(plan.args, "--draft-model"), QWEN4_DRAFT_DEFAULT);
    assert.equal(readArg(plan.args, "--num-spec-tokens"), "7");
    assert.equal(plan.env.SM75_ENABLE_P2P_DMA, "auto");
    assert.equal(plan.env.SM75_PREFILL_WS_MB, "auto");
    assert.equal(plan.env.NCCL_P2P_LEVEL, "SYS");
    assert.equal(plan.env.NCCL_IB_DISABLE, "1");
    assert.equal(plan.env.NCCL_SOCKET_IFNAME, "=lo");
    assert.equal(plan.env.NCCL_BUFFSIZE, "4194304");
    assert.equal(plan.env.LD_PRELOAD, undefined);
    assertNoCompressedAr(plan, "qwen4-lossless-plan");

    // Default Qwen4 plan (no extra env) must also stay 100% free of compressed AR
    const bareQ4 = syntheticQwen4Profile();
    delete bareQ4.env.SM75_ENABLE_P2P_DMA;
    delete bareQ4.env.SM75_PREFILL_WS_MB;
    assertNoCompressedAr(
      adapter.buildSm75RtLaunchPlan(bareQ4, {bin: "/usr/local/bin/sm75-rt"}),
      "qwen4-bare-plan",
    );
  });
});

// =============================================================================
// Test 4: card-rules.mjs / chat-config.mjs / model-launch.mjs rules & zero regression
// =============================================================================
describe("Test 4: card-rules.mjs / chat-config.mjs / model-launch.mjs contract", () => {
  test("Muse card matrix (2xT10 TP2, 4xT10 TP4 & DP2xTP2, 8xT10 TP8), 1M context, EP=1, and invalid rejections", async () => {
    const rules = await importAbs(CARD_RULES_PATH);
    const {
      CARDS,
      identify,
      recommend,
      conflict,
      resolveCard,
      validateCard,
      selectionOf,
      formatSm75RtPreview,
    } = rules;
    const templates = loadAllTemplates();

    const cardIds = CARDS.map((c) => c.id);
    assert.ok(cardIds.includes(MUSE_LONG_ID), `CARDS must include ${MUSE_LONG_ID}`);
    assert.ok(cardIds.includes(MUSE_MULTI_ID), `CARDS must include ${MUSE_MULTI_ID}`);
    for (const existing of EXISTING_CARD_IDS) {
      assert.ok(cardIds.includes(existing), `CARDS must retain existing card ${existing}`);
    }

    assert.equal(identify(MUSE_LONG_ID), MUSE_LONG_ID);
    assert.equal(identify(MUSE_MULTI_ID), MUSE_MULTI_ID);
    assert.equal(identify({id: "personal-muse", personal: true}), null);

    const museDef = resolveCard(templates, MUSE_LONG_ID);
    assert.equal(selectionOf(museDef).method, "none", "Muse long card must default to speculative decoding OFF");
    const museMultiDef = resolveCard(templates, MUSE_MULTI_ID);
    assert.equal(selectionOf(museMultiDef).method, "none", "Muse multi card must default to speculative decoding OFF");
    const museDflash = resolveCard(templates, MUSE_LONG_ID, {method: "dflash"});
    assert.equal(selectionOf(museDflash).draftTokens, 7, "Muse DFlash2 must default to 7 draft tokens when enabled");

    const topologies = [
      {cardId: MUSE_MULTI_ID, tp: 2, dp: 1, gpus: "0,1"},
      {cardId: MUSE_LONG_ID, tp: 4, dp: 1, gpus: "0,1,2,3"},
      {cardId: MUSE_MULTI_ID, tp: 2, dp: 2, gpus: "0,1,2,3"},
      {cardId: MUSE_LONG_ID, tp: 8, dp: 1, gpus: "0,1,2,3,4,5,6,7"},
    ];
    for (const topo of topologies) {
      const sel = {weight: "nvfp4", tp: topo.tp, dp: topo.dp, dcp: 1, context: 1048576};
      assert.equal(conflict(topo.cardId, sel), null, `Expected valid Muse topology ${JSON.stringify(topo)}`);
      const rec = recommend(topo.cardId, sel);
      assert.equal(rec.tp, topo.tp);
      assert.equal(rec.dp, topo.dp);
      assert.equal(rec.dcp, 1, `Muse must keep dcp=1 for TP=${topo.tp}/DP=${topo.dp}`);
      assert.equal(rec.ep, 1, `Muse must force ep=1 for TP=${topo.tp}/DP=${topo.dp}`);
      assert.equal(rec.engineRuntime, "sm75-rt");

      const built = resolveCard(templates, topo.cardId, sel);
      assert.strictEqual(validateCard(built), built);
      assert.equal(selectionOf(built).dcp, 1);
      assert.equal(selectionOf(built).ep, 1);
      assert.equal(selectionOf(built).tp, topo.tp);
      assert.equal(selectionOf(built).dp, topo.dp);
      assert.equal(readArg(built.args, "--max-model-len"), "1048576");
      assert.equal(built.env.CUDA_VISIBLE_DEVICES, topo.gpus);
      assert.equal(built.env.SM75_VISION, "ephemeral");
      assertNoCompressedAr(built, `${topo.cardId}-tp${topo.tp}-dp${topo.dp}`);

      const preview = formatSm75RtPreview(built);
      assert.equal(readArg(preview, "--arch"), "muse_glimmer");
      assert.equal(readArg(preview, "--parser"), "muse_glimmer");
      assert.equal(readArg(preview, "--dcp"), "1");
      assert.equal(readArg(preview, "--ep"), "1");
      assert.equal(readArg(preview, "--quant"), "nvfp4");
    }

    // Invalid Muse configurations must be rejected (incl. DCP != 1 per QA-N P1)
    for (const bad of [
      {dcp: 2},
      {tp: 4, dcp: 2},
      {tp: 8, dcp: 2},
      {tp: 8, dcp: 4},
      {ep: 2},
      {ep: 4},
      {ep: true},
      {tp: 8, dp: 2},
      {cache: "lmcache"},
      {engineRuntime: "vllm"},
      {context: 1048577},
    ]) {
      assert.ok(conflict(MUSE_LONG_ID, bad), `Expected Muse conflict for ${JSON.stringify(bad)}`);
      assert.throws(() => resolveCard(templates, MUSE_LONG_ID, bad));
    }

    // validateCard must also reject mutated DCP=2 on Muse
    const museDcp2 = resolveCard(templates, MUSE_LONG_ID, {tp: 4, dcp: 1});
    museDcp2.args[museDcp2.args.indexOf("--decode-context-parallel-size") + 1] = "2";
    assert.throws(() => validateCard(museDcp2), /DCP=1/);

    // Auto context (-1) and 1M boundary
    assert.equal(conflict(MUSE_LONG_ID, {context: -1}), null);
    assert.equal(conflict(MUSE_LONG_ID, {context: 1048576}), null);
  });

  test("chat-config.mjs and benchlocal-contract.mjs expose Muse reasoning_effort low/medium/high/xhigh, sampling, and ephemeral vision", async () => {
    const {chatConfig, harnessThinking, modelInput} = await importAbs(CHAT_CONFIG_PATH);
    const {thinkingCapabilities} = await importAbs(BENCHLOCAL_CONTRACT_PATH);
    const tmp = makeTempDir("sm75-muse-chat-");
    try {
      writeJson(path.join(tmp, "config.json"), {
        model_type: "muse_glimmer",
        vision_config: {hidden_size: 1536},
      });
      writeJson(path.join(tmp, "tokenizer_config.json"), {
        chat_template: "{{ enable_thinking }} {{ reasoning_effort }}",
      });
      const museProfile = syntheticMuseProfile({
        args: [
          tmp,
          "--reasoning-parser", "muse_glimmer",
          "--tool-call-parser", "muse_glimmer",
          "--override-generation-config", JSON.stringify({temperature: 1.0, top_p: 0.95, top_k: 64}),
        ],
        env: {SM75_VISION: "ephemeral"},
      });

      const cfg = chatConfig(museProfile);
      assert.equal(cfg.thinking, true);
      assert.equal(cfg.thinkingParser, "muse_glimmer");
      assert.deepEqual(cfg.sampling, {temperature: 1.0, top_p: 0.95, top_k: 64});
      assert.deepEqual(cfg.input, ["text", "image"]);

      const thinking = harnessThinking(museProfile);
      for (const level of ["low", "medium", "high", "xhigh"]) {
        assert.equal(
          thinking.reasoningEfforts?.[level],
          level,
          `Muse harnessThinking.reasoningEfforts must include '${level}'`,
        );
      }

      // Ephemeral vision keeps multimodal input enabled; SM75_VISION=0 switches to text-only
      assert.deepEqual(modelInput(museProfile), ["text", "image"]);
      assert.deepEqual(modelInput({...museProfile, env: {SM75_VISION: "0"}}), ["text"]);
      assert.deepEqual(modelInput({...museProfile, args: [...museProfile.args, "--vision", "off"]}), ["text"]);

      // BenchLocal capabilities align with C-008
      const caps = thinkingCapabilities(museProfile);
      assert.equal(caps.toggle, true);
      assert.equal(caps.parser, "muse_glimmer");
      assert.deepEqual(caps.effort, ["low", "medium", "high", "xhigh"]);

      // Zero regression on Qwen4 & Qwen3 thinking parsers (use independent non-Muse paths)
      const q4Thinking = harnessThinking({args: [QWEN4_MODEL_DEFAULT, "--reasoning-parser", "qwen4"]});
      assert.deepEqual(Object.keys(q4Thinking.reasoningEfforts).sort(), ["high", "low", "off", "xhigh"]);
      const q3Thinking = harnessThinking({args: ["/models/Qwen3.8-27B-FP8", "--reasoning-parser", "qwen3"]});
      assert.deepEqual(Object.keys(q3Thinking.reasoningEfforts).sort(), ["high", "low", "medium", "off"]);
    } finally {
      fs.rmSync(tmp, {recursive: true, force: true});
    }
  });

  test("model-launch.mjs detects ModelOpt NVFP4 Muse checkpoint and validates preflight/drafts", async () => {
    const {modelFormat, preflightModel, createModelDraft} = await importAbs(MODEL_LAUNCH_PATH);
    const tmp = makeTempDir("sm75-muse-launch-");
    const draftTmp = makeTempDir("sm75-muse-draft-");
    try {
      const museCfg = {
        model_type: "muse_glimmer",
        architectures: ["MuseGlimmerForConditionalGeneration"],
        text_config: {vocab_size: 202048, dtype: "bfloat16"},
        quantization_config: {
          quant_method: "modelopt",
          quant_algo: "MIXED_PRECISION",
          config_groups: {text: {algo: "NVFP4"}},
        },
      };
      assert.equal(modelFormat(museCfg), "nvfp4");
      writeJson(path.join(tmp, "config.json"), museCfg);
      fs.writeFileSync(path.join(tmp, "model.safetensors"), "");
      writeJson(path.join(draftTmp, "config.json"), {text_config: {vocab_size: 202048}});

      const museProf = syntheticMuseProfile({
        args: [
          tmp,
          "--dtype", "float16",
          "--tensor-parallel-size", "4",
          "--data-parallel-size", "1",
          "--speculative-config", JSON.stringify({
            method: "dflash",
            num_speculative_tokens: 15,
            model: draftTmp,
          }),
        ],
      });
      assert.equal(preflightModel(museProf, {cards: [{}, {}, {}, {}]}).ok, true);

      // Mismatched draft vocab must fail preflight
      writeJson(path.join(draftTmp, "config.json"), {text_config: {vocab_size: 151936}});
      assert.throws(() => preflightModel(museProf, {cards: [{}, {}, {}, {}]}), /词表/);

      // End-to-end preset draft check when generated workbench/profiles exist (e.g., Gate 2 container)
      if (fs.existsSync(path.join(GENERATED_PROFILES_DIR, `${MUSE_LONG_ID}.json`))) {
        const res = createModelDraft(
          {path: tmp, name: "Muse-Glimmer-1.5-30B-NVFP4", modelType: "muse_glimmer", format: "nvfp4", role: "main"},
          null,
          {settings: {cacheRoot: "/data/cache"}, cards: [{}, {}, {}, {}], preset: MUSE_LONG_ID},
        );
        assert.equal(res.profile.sourceCardId, MUSE_LONG_ID);
        assert.equal(res.profile.engineRuntime, "sm75-rt");
        assert.throws(
          () => createModelDraft(
            {path: tmp, name: "Qwen4-Fake", modelType: "qwen4_exp", format: "nvfp4", role: "main"},
            null,
            {settings: {cacheRoot: "/data/cache"}, cards: [{}, {}, {}, {}], preset: MUSE_LONG_ID},
          ),
        );
      }
    } finally {
      fs.rmSync(tmp, {recursive: true, force: true});
      fs.rmSync(draftTmp, {recursive: true, force: true});
    }
  });

  test("existing Qwen4 and Qwen3.8 cards have zero regression", async () => {
    const {resolveCard, validateCard, selectionOf, conflict} = await importAbs(CARD_RULES_PATH);
    const templates = loadAllTemplates();
    for (const id of EXISTING_CARD_IDS) {
      const p = resolveCard(templates, id);
      assert.strictEqual(validateCard(p), p);
      assert.equal(p.engineRuntime, "sm75-rt");
      assert.equal(selectionOf(p).denseQuant, "int8-group128");
      assert.equal(selectionOf(p).lmHeadQuant, "w8a16");
      assertNoCompressedAr(p, id);
    }
    const q4Tp4 = resolveCard(templates, "qwen4-35b-a3b-multi", {weight: "nvfp4", tp: 4});
    assert.equal(selectionOf(q4Tp4).ep, 4);
    assert.equal(selectionOf(q4Tp4).kv, "fp8");
    const q4Tp8 = resolveCard(templates, "qwen4-35b-a3b-multi", {weight: "fp8", tp: 8});
    assert.equal(selectionOf(q4Tp8).ep, 4);
    assert.equal(selectionOf(q4Tp8).dcp, 4);
    assert.ok(conflict("qwen4-35b-a3b-multi", {method: "dspark"}));
    assert.ok(conflict("qwen38-27b-long", {kv: "nvfp4"}));
    assert.ok(conflict("qwen38-27b-multi", {tp: 4, ep: 4}));
    assert.ok(conflict("qwen4-35b-a3b-long", {cache: "lmcache"}));
  });
});

// =============================================================================
// Test 5: Red-line guardrails (docker/v0.1.8, pure LF, browser safety, Pure-RT)
// =============================================================================
describe("Test 5: red-line guardrails", () => {
  test("zero dependency on forbidden legacy docker directory across rt/ultra and Dockerfile.rt-ultra", () => {
    const files = walkFiles(ULTRA_ROOT, [".mjs", ".js", ".json", ".sh", ".html", ".css", ".md"]);
    if (fs.existsSync(DOCKERFILE_ULTRA)) files.push(DOCKERFILE_ULTRA);
    for (const file of files) {
      const content = fs.readFileSync(file, "utf8");
      assert.ok(
        !content.toLowerCase().includes(FORBIDDEN_LEGACY_DOCKER_TOKEN),
        `Forbidden reference to ${FORBIDDEN_LEGACY_DOCKER_TOKEN} found in ${file}`,
      );
    }
  });

  test("zero FP8/INT8 compressed AllReduce tokens across rt/ultra JS/MJS/JSON", () => {
    const files = walkFiles(ULTRA_ROOT, [".mjs", ".js", ".json"]);
    for (const file of files) {
      const content = fs.readFileSync(file, "utf8");
      assert.ok(
        !COMPRESSED_AR_PATTERN.test(content),
        `Forbidden compressed AllReduce token found in ${file}`,
      );
    }
  });

  test("all target files are pure LF (CR = 0), card-rules.mjs is browser-safe, and adapter has no Python fallback", () => {
    const targets = [
      ROOT_ADAPTER_PATH,
      CONSOLE_ADAPTER_PATH,
      CARD_RULES_PATH,
      CARD_STORE_PATH,
      CHAT_CONFIG_PATH,
      MODEL_LAUNCH_PATH,
      BENCHLOCAL_CONTRACT_PATH,
      VERIFY_BUNDLES_PATH,
      path.join(PROFILES_DIR, `${MUSE_LONG_ID}.json`),
      path.join(PROFILES_DIR, `${MUSE_MULTI_ID}.json`),
      fileURLToPath(import.meta.url),
    ];
    for (const file of targets) {
      if (!fs.existsSync(file)) continue;
      assertPureLf(file);
    }

    const cardRulesSrc = fs.readFileSync(CARD_RULES_PATH, "utf8");
    assert.ok(
      !/(?:from\s+['"]node:|import\s*\(\s*['"]node:|require\s*\(\s*['"]node:)/.test(cardRulesSrc),
      "card-rules.mjs must stay browser-safe with zero node:* imports",
    );

    const adapterSrc = fs.readFileSync(ROOT_ADAPTER_PATH, "utf8");
    assert.ok(
      !/\bspawn\s*\(\s*['"]python|\bvllm\s+serve\b/i.test(adapterSrc),
      "dual_engine_adapter.mjs must not introduce Python/vLLM fallback",
    );
  });
});
