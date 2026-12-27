// SPDX-License-Identifier: Apache-2.0
// Ultra Workbench & Contract Automated Test Suite for v0.2.2.0 (`C-107`, Task T1B-H4).
// Locks down:
//   1. `dual_engine_adapter.mjs` SHA-256 byte-for-byte parity + pure LF (CR=0)
//   2. Zero lossy AR red-line guard (strips/rejects INT8/FP8 AR flags & env vars)
//   3. 4 minimal C-107 controls (V5 SSD cache, Disk-PLE/RAM-PLE, Chunk-12K / Muse-2048 lock,
//      Unified Vision Mode default ephemeral + 2048 MiB embed cache)
//   4. 7 L3 SSD Prometheus metrics (`sm75_ssd_kv_*`) exact numeric extraction via telemetry.mjs
//   5. No-clutter UI guard (no PAIR_SPLIT_KV / zstd / pinned_slots / read_threads raw knobs)
//   6. Zero intrusion into forbidden legacy `docker/v0.1.8/` directory
// Zero external npm dependencies: Node.js built-ins only.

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
const DOCKERFILE_ULTRA = path.join(REPO_ROOT, "rt", "docker", "Dockerfile.rt-ultra");

const ROOT_ADAPTER_PATH = path.join(ULTRA_ROOT, "dual_engine_adapter.mjs");
const CONSOLE_ADAPTER_PATH = path.join(CONSOLE_DIR, "dual_engine_adapter.mjs");
const CARD_RULES_PATH = path.join(PUBLIC_DIR, "card-rules.mjs");
const CARD_UI_PATH = path.join(PUBLIC_DIR, "card-ui.js");
const CARD_STORE_PATH = path.join(CONSOLE_DIR, "card-store.mjs");
const MODEL_LAUNCH_PATH = path.join(CONSOLE_DIR, "model-launch.mjs");
const TELEMETRY_PATH = path.join(CONSOLE_DIR, "telemetry.mjs");
const LIVE_SUMMARY_JS_PATH = path.join(PUBLIC_DIR, "live-summary.js");
const VERIFY_BUNDLES_PATH = path.join(CONSOLE_DIR, "verify-client-bundles.mjs");

const Q4_LONG_ID = "qwen4-35b-a3b-long";
const Q4_MULTI_ID = "qwen4-35b-a3b-multi";
const Q38_LONG_ID = "qwen38-27b-long";
const Q38_MULTI_ID = "qwen38-27b-multi";
const MUSE_LONG_ID = "muse-glimmer-1.5-30b-long";
const MUSE_MULTI_ID = "muse-glimmer-1.5-30b-multi";

const FORBIDDEN_LEGACY_DOCKER_TOKEN = ["docker", "v0.1.8"].join("/");

const FORBIDDEN_LOSSY_AR_ENV_KEYS = Object.freeze([
  "FASTLLM_QWEN4_INT8_AR",
  "SM75_INT8_AR",
  "SM75_FP8_AR",
]);

const LOSSY_AR_PATTERN = /(?:^|[^A-Za-z0-9])(?:FASTLLM_QWEN4_INT8_AR|SM75_INT8_AR|SM75_FP8_AR|SM75_COMPRESS_AR|SM75_FP8_ALLREDUCE|VLLM_ALLREDUCE_FP8|NCCL_ALLREDUCE_INT8|(?:fp8|int8)[_-](?:compress(?:ed)?[_-])?(?:ar|all[_-]?reduce)|compress(?:ed)?[_-](?:ar|all[_-]?reduce))(?:$|[^A-Za-z0-9])/i;

const FORBIDDEN_CLUTTER_KNOBS = Object.freeze([
  "PAIR_SPLIT_KV",
  "zstd",
  "pinned_slots",
  "read_threads",
]);

const FROZEN_V0220_CONTROLS = Object.freeze([
  "ssdCacheDir",
  "ssdCacheMaxGb",
  "pleRamMode",
  "prefillChunkMode",
  "visionResidencyMode",
  "imageEmbedCacheMb",
]);

const SSD_KV_METRIC_FIXTURES = Object.freeze({
  sm75_ssd_kv_used_bytes: 12884901888,
  sm75_ssd_kv_quota_bytes: 274877906944,
  sm75_ssd_kv_restore_bytes_total: 4294967296,
  sm75_ssd_kv_restore_mib_per_s: 1942.75,
  sm75_ssd_kv_hit_tokens_total: 524288,
  sm75_ssd_kv_skipped_quota_total: 3,
  sm75_ssd_kv_d2_defer_timeouts_total: 1,
});

const SSD_KV_METRIC_NAMES = Object.freeze(Object.keys(SSD_KV_METRIC_FIXTURES));

const FLAG_ALIASES = new Map([
  ["-tp", "--tensor-parallel-size"],
  ["-dp", "--data-parallel-size"],
  ["-ep", "--expert-parallel-size"],
  ["-dcp", "--decode-context-parallel-size"],
  ["-q", "--quantization"],
]);

function sha256Hex(buffer) {
  return crypto.createHash("sha256").update(buffer).digest("hex");
}

function assertPureLf(filePath) {
  const buf = fs.readFileSync(filePath);
  let crCount = 0;
  for (let i = 0; i < buf.length; i++) {
    if (buf[i] === 0x0d) crCount++;
  }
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

function hasFlag(args, flag) {
  if (!Array.isArray(args)) return false;
  return args.some((tok) => {
    const s = String(tok);
    const eq = s.indexOf("=");
    const name = (eq >= 0 ? s.slice(0, eq) : s).replaceAll("_", "-");
    return (FLAG_ALIASES.get(name) ?? name) === flag;
  });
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

function assertNoLossyArEmitted(plan, label) {
  const env = plan?.env || {};
  for (const key of FORBIDDEN_LOSSY_AR_ENV_KEYS) {
    assert.equal(env[key], undefined, `${label}: forbidden lossy AR env ${key} must not be emitted`);
  }
  for (const [k, v] of Object.entries(env)) {
    assert.ok(!LOSSY_AR_PATTERN.test(k), `${label}: forbidden lossy AR env key emitted: ${k}`);
    assert.ok(!LOSSY_AR_PATTERN.test(String(v ?? "")), `${label}: forbidden lossy AR env value emitted for ${k}: ${v}`);
  }
  for (const tok of plan?.args || []) {
    assert.ok(!LOSSY_AR_PATTERN.test(String(tok)), `${label}: forbidden lossy AR CLI arg emitted: ${tok}`);
  }
  for (const tok of plan?.displayCommand || []) {
    assert.ok(!LOSSY_AR_PATTERN.test(String(tok)), `${label}: forbidden lossy AR displayCommand token emitted: ${tok}`);
  }
}

function renderCardDom(mountCards, templates, baseProfiles, cardId = Q4_MULTI_ID) {
  const handlers = {};
  const live = {};
  const root = {
    innerHTML: "",
    inert: false,
    addEventListener(event, handler) { handlers[event] = handler; },
    querySelectorAll() { return []; },
    querySelector(selector) { return selector === "[data-live]" ? live : {open: false}; },
    replaceChildren() { this.innerHTML = ""; },
  };
  const api = async (url) => {
    if (url === "/console-api/card-templates") return templates;
    return {ok: true};
  };
  const settings = {defaultProfile: baseProfiles[0].id, autoStart: true};
  const ui = mountCards({getElementById() { return root; }}, {
    api,
    notify() {},
    guard: async () => true,
    canRestart: () => true,
    reload: async () => ui.sync(baseProfiles, [], settings),
  });
  return {
    root,
    handlers,
    live,
    ui,
    async init() {
      await ui.sync(baseProfiles, [], settings);
      await handlers.click({target: {closest: () => ({dataset: {do: "card-edit", cardId: cardId || baseProfiles[0].id}})}});
    },
  };
}

function pickSummaryMetric(obj, candidates) {
  if (!obj || typeof obj !== "object") return undefined;
  for (const key of candidates) {
    if (Object.hasOwn(obj, key) && obj[key] !== undefined) return obj[key];
  }
  return undefined;
}

// =============================================================================
// Suite 1: dual_engine_adapter.mjs SHA-256 parity & pure LF
// =============================================================================
describe("Suite 1: dual_engine_adapter.mjs SHA-256 parity & pure LF", () => {
  test("both adapter copies are byte-for-byte identical, pure LF, and free of Python fallback", () => {
    assert.ok(fs.existsSync(ROOT_ADAPTER_PATH), `Missing ${ROOT_ADAPTER_PATH}`);
    assert.ok(fs.existsSync(CONSOLE_ADAPTER_PATH), `Missing ${CONSOLE_ADAPTER_PATH}`);
    const rootBuf = assertPureLf(ROOT_ADAPTER_PATH);
    const consoleBuf = assertPureLf(CONSOLE_ADAPTER_PATH);
    const rootSha = sha256Hex(rootBuf);
    const consoleSha = sha256Hex(consoleBuf);
    assert.equal(rootSha, consoleSha, `SHA-256 mismatch: root=${rootSha} console=${consoleSha}`);
    assert.ok(rootBuf.equals(consoleBuf), "dual_engine_adapter.mjs copies must match byte-for-byte");

    const src = rootBuf.toString("utf8");
    assert.ok(
      !/\bspawn\s*\(\s*['"]python|\bvllm\s+serve\b/i.test(src),
      "dual_engine_adapter.mjs must not invoke Python or vLLM",
    );
  });

  test("v0.2.2.0 Ultra console modules and test files are pure LF (CR=0) and card-rules.mjs is browser-safe", () => {
    const files = [
      ROOT_ADAPTER_PATH,
      CONSOLE_ADAPTER_PATH,
      CARD_RULES_PATH,
      CARD_UI_PATH,
      CARD_STORE_PATH,
      MODEL_LAUNCH_PATH,
      TELEMETRY_PATH,
      LIVE_SUMMARY_JS_PATH,
      VERIFY_BUNDLES_PATH,
      path.join(ULTRA_ROOT, "tools", "test-rules.mjs"),
      path.join(ULTRA_ROOT, "tools", "test-metrics.mjs"),
      path.join(ULTRA_ROOT, "tools", "test_ui.mjs"),
      fileURLToPath(import.meta.url),
    ];
    for (const file of files) {
      assert.ok(fs.existsSync(file), `Expected file missing: ${file}`);
      assertPureLf(file);
    }
    const rulesSrc = fs.readFileSync(CARD_RULES_PATH, "utf8");
    assert.ok(
      !/(?:from\s+['"]node:|import\s*\(\s*['"]node:|require\s*\(\s*['"]node:)/.test(rulesSrc),
      "card-rules.mjs must stay browser-safe with zero node:* imports",
    );
  });

  test("Ultra JS/MJS sources contain zero private host mount or internal LAN IP leaks", () => {
    const files = walkFiles(ULTRA_ROOT, [".js", ".mjs"]);
    assert.ok(files.length > 0, "expected JS/MJS sources under rt/ultra/");
    const privateMountRe = new RegExp(["/", "mnt", "/", "cache\\b"].join(""), "i");
    const privateLanRe = new RegExp(["\\b10", "76", "6", "(?:\\d{1,3}|x)\\b"].join("\\."), "i");
    for (const file of files) {
      const src = fs.readFileSync(file, "utf8");
      assert.ok(!privateMountRe.test(src), `Forbidden private cache mount leak found in ${file}`);
      assert.ok(!privateLanRe.test(src), `Forbidden private LAN IP leak found in ${file}`);
    }
  });
});

// =============================================================================
// Suite 2: Zero Lossy AR Red-Line Guard
// =============================================================================
describe("Suite 2: zero lossy AR red-line guard", () => {
  test("adapter strips or rejects FASTLLM_QWEN4_INT8_AR, SM75_INT8_AR, SM75_FP8_AR and never emits compressed AR flags", async () => {
    const adapter = await importAbs(ROOT_ADAPTER_PATH);
    const rules = await importAbs(CARD_RULES_PATH);
    const templates = loadAllTemplates();

    // Clean baseline across all 6 cards never emits compressed AR flags or env vars.
    for (const card of rules.CARDS) {
      const prof = rules.resolveCard(templates, card.id);
      const plan = adapter.buildSm75RtLaunchPlan(prof, {bin: "/usr/local/bin/sm75-rt"});
      assertNoLossyArEmitted(plan, `default:${card.id}`);
    }

    // Each forbidden env key individually must be either rejected (thrown) or stripped cleanly.
    const baseQ4 = rules.resolveCard(templates, Q4_MULTI_ID, {weight: "nvfp4", kv: "nvfp4", method: "dflash"});
    for (const key of FORBIDDEN_LOSSY_AR_ENV_KEYS) {
      const poisoned = structuredClone(baseQ4);
      poisoned.env = {...poisoned.env, [key]: "1"};
      let plan = null;
      let threw = false;
      try {
        plan = adapter.buildSm75RtLaunchPlan(poisoned, {bin: "/usr/local/bin/sm75-rt"});
      } catch (err) {
        threw = true;
        assert.match(String(err.message || err), /AR|AllReduce|有损|lossy|压缩|FASTLLM|SM75/i,
          `rejection for ${key} should explain why it was blocked`);
      }
      if (!threw) {
        assert.equal(plan.env[key], undefined, `adapter must strip forbidden env ${key}`);
        assertNoLossyArEmitted(plan, `stripped:${key}`);
      }
    }

    // Combined poisoned env + CLI flags must also never leak into plan.env/args/displayCommand.
    const multiPoison = structuredClone(baseQ4);
    multiPoison.env = {
      ...multiPoison.env,
      FASTLLM_QWEN4_INT8_AR: "1",
      SM75_INT8_AR: "1",
      SM75_FP8_AR: "1",
      SM75_COMPRESS_AR: "fp8",
      SM75_FP8_ALLREDUCE: "1",
      VLLM_ALLREDUCE_FP8: "1",
      NCCL_ALLREDUCE_INT8: "1",
    };
    let multiPlan = null;
    try {
      multiPlan = adapter.buildSm75RtLaunchPlan(multiPoison, {bin: "/usr/local/bin/sm75-rt"});
    } catch {
      multiPlan = null;
    }
    if (multiPlan) {
      assertNoLossyArEmitted(multiPlan, "multi-poison");
    }

    // Poisoned CLI flags on args must either be rejected or stripped by adapter.
    for (const badFlag of ["--int8-ar", "--fp8-ar", "--compressed-ar"]) {
      const flagged = structuredClone(baseQ4);
      flagged.args = [...flagged.args, badFlag];
      let flaggedPlan = null;
      try {
        flaggedPlan = adapter.buildSm75RtLaunchPlan(flagged, {bin: "/usr/local/bin/sm75-rt"});
      } catch {
        flaggedPlan = null;
      }
      if (flaggedPlan) {
        assertNoLossyArEmitted(flaggedPlan, `cli:${badFlag}`);
      }
    }
  });
});

// =============================================================================
// Suite 3: 4 New Minimal Controls Contract (`C-107`)
// =============================================================================
describe("Suite 3: C-107 4 minimal controls contract", () => {
  test("Control 1: L3 V5 SSD Prefix Cache (ssdCacheDir, ssdCacheMaxGb -> --ssd-cache-dir, --ssd-cache-max-gb, SM75_SSD_CACHE_DIR)", async () => {
    const rules = await importAbs(CARD_RULES_PATH);
    const adapter = await importAbs(ROOT_ADAPTER_PATH);
    const templates = loadAllTemplates();

    // Empty/unset dir disables L3 SSD cache cleanly on both Qwen4 and Muse.
    for (const cardId of [Q4_MULTI_ID, MUSE_LONG_ID]) {
      const disabled = rules.resolveCard(templates, cardId, {ssdCacheDir: ""});
      assert.strictEqual(rules.validateCard(disabled), disabled);
      const selOff = rules.selectionOf(disabled);
      assert.ok(!selOff.ssdCacheDir, `${cardId}: empty ssdCacheDir must stay disabled`);
      const planOff = adapter.buildSm75RtLaunchPlan(disabled, {bin: "/usr/local/bin/sm75-rt"});
      assert.equal(readArg(planOff.args, "--ssd-cache-dir"), null, `${cardId}: disabled SSD must omit --ssd-cache-dir`);
      assert.equal(planOff.env.SM75_SSD_CACHE_DIR, undefined, `${cardId}: disabled SSD must omit SM75_SSD_CACHE_DIR`);
    }

    // Enabled L3 SSD cache with explicit dir and quota round-trips and matches CLI preview.
    const ssdDir = "/var/cache/sm75-ssd";
    const enabled = rules.resolveCard(templates, Q4_MULTI_ID, {
      ssdCacheDir: ssdDir,
      ssdCacheMaxGb: 256,
    });
    assert.strictEqual(rules.validateCard(enabled), enabled);
    const selOn = rules.selectionOf(enabled);
    assert.equal(selOn.ssdCacheDir, ssdDir);
    assert.equal(selOn.ssdCacheMaxGb, 256);

    const planOn = adapter.buildSm75RtLaunchPlan(enabled, {bin: "/usr/local/bin/sm75-rt"});
    const previewOn = rules.formatSm75RtPreview(enabled);
    assert.equal(readArg(planOn.args, "--ssd-cache-dir"), ssdDir);
    assert.equal(readArg(planOn.args, "--ssd-cache-max-gb"), "256");
    assert.equal(planOn.env.SM75_SSD_CACHE_DIR, ssdDir);
    assert.equal(readArg(previewOn, "--ssd-cache-dir"), ssdDir);
    assert.equal(readArg(previewOn, "--ssd-cache-max-gb"), "256");

    // Muse-Glimmer also supports V5 SSD cache + custom quota.
    const museSsd = rules.resolveCard(templates, MUSE_LONG_ID, {
      ssdCacheDir: ssdDir,
      ssdCacheMaxGb: 512,
    });
    const musePlan = adapter.buildSm75RtLaunchPlan(museSsd, {bin: "/usr/local/bin/sm75-rt"});
    assert.equal(readArg(musePlan.args, "--ssd-cache-dir"), ssdDir);
    assert.equal(readArg(musePlan.args, "--ssd-cache-max-gb"), "512");
    assert.equal(musePlan.env.SM75_SSD_CACHE_DIR, ssdDir);

    // Invalid quota values must be rejected.
    for (const badMaxGb of [0, -10, Number.NaN, "abc"]) {
      assert.ok(rules.conflict(Q4_MULTI_ID, {ssdCacheDir: ssdDir, ssdCacheMaxGb: badMaxGb}),
        `expected conflict for ssdCacheMaxGb=${badMaxGb}`);
      assert.throws(() => rules.resolveCard(templates, Q4_MULTI_ID, {ssdCacheDir: ssdDir, ssdCacheMaxGb: badMaxGb}));
    }
  });

  test("Control 2: Disk-PLE / RAM-PLE (pleRamMode: auto|ram|disk -> SM75_PLE_RAM_MODE=auto|ram|mmap)", async () => {
    const rules = await importAbs(CARD_RULES_PATH);
    const adapter = await importAbs(ROOT_ADAPTER_PATH);
    const templates = loadAllTemplates();

    for (const [mode, expectedEnv] of [
      ["auto", "auto"],
      ["ram", "ram"],
      ["disk", "mmap"],
    ]) {
      const prof = rules.resolveCard(templates, Q4_MULTI_ID, {pleRamMode: mode});
      assert.strictEqual(rules.validateCard(prof), prof);
      assert.equal(rules.selectionOf(prof).pleRamMode, mode, `selectionOf round-trip failed for pleRamMode=${mode}`);
      const plan = adapter.buildSm75RtLaunchPlan(prof, {bin: "/usr/local/bin/sm75-rt"});
      assert.equal(plan.env.SM75_PLE_RAM_MODE, expectedEnv,
        `pleRamMode=${mode} must map to SM75_PLE_RAM_MODE=${expectedEnv}`);
    }

    // Invalid pleRamMode must be rejected.
    for (const bad of ["swap", "nvme", "bogus"]) {
      assert.ok(rules.conflict(Q4_MULTI_ID, {pleRamMode: bad}), `expected conflict for pleRamMode=${bad}`);
      assert.throws(() => rules.resolveCard(templates, Q4_MULTI_ID, {pleRamMode: bad}));
    }
  });

  test("Control 3: Chunk-12K auto-tuning (auto|12288|5120 -> --prefill-chunk-12k) and Muse-Glimmer locked at 2048", async () => {
    const rules = await importAbs(CARD_RULES_PATH);
    const adapter = await importAbs(ROOT_ADAPTER_PATH);
    const templates = loadAllTemplates();

    // Qwen4 supports auto | 12288 | 5120.
    const q4Auto = rules.resolveCard(templates, Q4_MULTI_ID, {prefillChunkMode: "auto"});
    assert.strictEqual(rules.validateCard(q4Auto), q4Auto);
    assert.equal(rules.selectionOf(q4Auto).prefillChunkMode, "auto");
    assert.doesNotThrow(() => adapter.buildSm75RtLaunchPlan(q4Auto, {bin: "/usr/local/bin/sm75-rt"}));

    const q4Chunk12k = rules.resolveCard(templates, Q4_MULTI_ID, {prefillChunkMode: "12288"});
    assert.strictEqual(rules.validateCard(q4Chunk12k), q4Chunk12k);
    assert.equal(rules.selectionOf(q4Chunk12k).prefillChunkMode, "12288");
    const plan12k = adapter.buildSm75RtLaunchPlan(q4Chunk12k, {bin: "/usr/local/bin/sm75-rt"});
    assert.ok(hasFlag(plan12k.args, "--prefill-chunk-12k"),
      "prefillChunkMode=12288 on Qwen4 must emit --prefill-chunk-12k");
    assert.equal(readArg(plan12k.args, "--max-num-batched-tokens"), "12288");

    const q4Chunk5k = rules.resolveCard(templates, Q4_MULTI_ID, {prefillChunkMode: "5120"});
    assert.strictEqual(rules.validateCard(q4Chunk5k), q4Chunk5k);
    assert.equal(rules.selectionOf(q4Chunk5k).prefillChunkMode, "5120");
    const plan5k = adapter.buildSm75RtLaunchPlan(q4Chunk5k, {bin: "/usr/local/bin/sm75-rt"});
    assert.ok(
      !hasFlag(plan5k.args, "--prefill-chunk-12k") || ["0", "false", "off"].includes(String(readArg(plan5k.args, "--prefill-chunk-12k")).toLowerCase()),
      "prefillChunkMode=5120 must not enable --prefill-chunk-12k",
    );
    assert.equal(readArg(plan5k.args, "--max-num-batched-tokens"), "5120");

    // Muse-Glimmer cards STRICTLY locked at 2048 for SWA-2048 ring safety.
    for (const museId of [MUSE_LONG_ID, MUSE_MULTI_ID]) {
      const museDef = rules.resolveCard(templates, museId);
      const musePlan = adapter.buildSm75RtLaunchPlan(museDef, {bin: "/usr/local/bin/sm75-rt"});
      assert.ok(!hasFlag(musePlan.args, "--prefill-chunk-12k"), `${museId}: must NEVER emit --prefill-chunk-12k`);
      assert.equal(readArg(musePlan.args, "--max-num-batched-tokens"), "2048",
        `${museId}: must stay strictly locked at 2048 for SWA-2048 ring safety`);

      for (const forbiddenChunk of ["12288", "5120"]) {
        const conflictMsg = rules.conflict(museId, {prefillChunkMode: forbiddenChunk});
        if (conflictMsg) {
          assert.throws(() => rules.resolveCard(templates, museId, {prefillChunkMode: forbiddenChunk}));
        } else {
          // If clamped rather than rejected, output must still stay strictly locked at 2048 with no --prefill-chunk-12k.
          const clamped = rules.resolveCard(templates, museId, {prefillChunkMode: forbiddenChunk});
          const clampedPlan = adapter.buildSm75RtLaunchPlan(clamped, {bin: "/usr/local/bin/sm75-rt"});
          assert.ok(!hasFlag(clampedPlan.args, "--prefill-chunk-12k"),
            `${museId}: clamped ${forbiddenChunk} must NEVER emit --prefill-chunk-12k`);
          assert.equal(readArg(clampedPlan.args, "--max-num-batched-tokens"), "2048",
            `${museId}: clamped ${forbiddenChunk} must stay strictly locked at 2048`);
        }
      }
    }

    // Invalid chunk mode must be rejected.
    assert.ok(rules.conflict(Q4_MULTI_ID, {prefillChunkMode: "99999"}));
    assert.throws(() => rules.resolveCard(templates, Q4_MULTI_ID, {prefillChunkMode: "99999"}));
  });

  test("Control 4: Unified Vision Mode (ephemeral default for Qwen4 & Muse + imageEmbedCacheMb=2048)", async () => {
    const rules = await importAbs(CARD_RULES_PATH);
    const adapter = await importAbs(ROOT_ADAPTER_PATH);
    const templates = loadAllTemplates();

    // BOTH Qwen4 and Muse default to ephemeral vision + 2048 MiB embed cache.
    for (const cardId of [Q4_LONG_ID, Q4_MULTI_ID, MUSE_LONG_ID, MUSE_MULTI_ID]) {
      const def = rules.resolveCard(templates, cardId);
      const sel = rules.selectionOf(def);
      assert.equal(sel.visionResidencyMode, "ephemeral", `${cardId}: default visionResidencyMode must be ephemeral`);
      assert.equal(sel.imageEmbedCacheMb, 2048, `${cardId}: default imageEmbedCacheMb must be 2048`);

      const plan = adapter.buildSm75RtLaunchPlan(def, {bin: "/usr/local/bin/sm75-rt"});
      assert.equal(plan.env.SM75_VISION, "ephemeral", `${cardId}: default SM75_VISION must be ephemeral`);
      assert.equal(plan.metadata.visionEnabled, true);
      assert.equal(readArg(plan.args, "--image-embed-cache-mb"), "2048",
        `${cardId}: must emit --image-embed-cache-mb 2048`);
      const preview = rules.formatSm75RtPreview(def);
      assert.equal(readArg(preview, "--image-embed-cache-mb"), "2048");
    }

    // Explicit resident / ephemeral / off modes and custom embed cache size.
    for (const [mode, expectedEnv, expectEnabled, expectOffFlag] of [
      ["ephemeral", "ephemeral", true, false],
      ["resident", "resident", true, false],
      ["off", "0", false, true],
    ]) {
      const prof = rules.resolveCard(templates, Q4_MULTI_ID, {
        visionResidencyMode: mode,
        imageEmbedCacheMb: 4096,
      });
      assert.strictEqual(rules.validateCard(prof), prof);
      const sel = rules.selectionOf(prof);
      assert.equal(sel.visionResidencyMode, mode);
      assert.equal(sel.imageEmbedCacheMb, 4096);

      const plan = adapter.buildSm75RtLaunchPlan(prof, {bin: "/usr/local/bin/sm75-rt"});
      assert.equal(plan.env.SM75_VISION, expectedEnv);
      assert.equal(plan.metadata.visionEnabled, expectEnabled);
      assert.equal(readArg(plan.args, "--vision"), expectOffFlag ? "off" : null);
      assert.equal(readArg(plan.args, "--image-embed-cache-mb"), "4096");
    }

    // Zero embed cache disables cache cleanly.
    const zeroCache = rules.resolveCard(templates, Q4_MULTI_ID, {imageEmbedCacheMb: 0});
    assert.equal(readArg(adapter.buildSm75RtLaunchPlan(zeroCache, {bin: "/usr/local/bin/sm75-rt"}).args, "--image-embed-cache-mb"), "0");

    // Invalid vision mode and negative embed cache must be rejected.
    assert.ok(rules.conflict(Q4_MULTI_ID, {visionResidencyMode: "lazy"}));
    assert.throws(() => rules.resolveCard(templates, Q4_MULTI_ID, {visionResidencyMode: "lazy"}));
    assert.ok(rules.conflict(Q4_MULTI_ID, {imageEmbedCacheMb: -1}));
    assert.throws(() => rules.resolveCard(templates, Q4_MULTI_ID, {imageEmbedCacheMb: -1}));

    // Existing Qwen3.8 cards still resolve cleanly with zero regression.
    for (const q38Id of [Q38_LONG_ID, Q38_MULTI_ID]) {
      const q38 = rules.resolveCard(templates, q38Id);
      assert.strictEqual(rules.validateCard(q38), q38);
      assert.equal(q38.engineRuntime, "sm75-rt");
    }
  });

  test("All 6 built-in cards default to --kv-cache-dtype fp8 (nvfp4 optional on Qwen4 & Muse)", async () => {
    const rules = await importAbs(CARD_RULES_PATH);
    const adapter = await importAbs(ROOT_ADAPTER_PATH);
    const templates = loadAllTemplates();

    assert.equal(rules.CARDS.length, 6, "expected exactly 6 built-in cards");
    for (const card of rules.CARDS) {
      assert.equal(card.defaults.kv, "fp8", `${card.id}: defaults.kv must be fp8`);
      const prof = rules.resolveCard(templates, card.id);
      assert.strictEqual(rules.validateCard(prof), prof);
      assert.equal(rules.selectionOf(prof).kv, "fp8", `${card.id}: selectionOf().kv must default to fp8`);
      const plan = adapter.buildSm75RtLaunchPlan(prof, {bin: "/usr/local/bin/sm75-rt"});
      assert.equal(readArg(plan.args, "--kv-cache-dtype"), "fp8", `${card.id}: launch plan must default to --kv-cache-dtype fp8`);
      assert.equal(rules.selectionOf(prof).ssdCacheDir || "", "", `${card.id}: L3 V5 SSD cache must default to OFF`);
      assert.equal(readArg(plan.args, "--ssd-cache-dir"), null, `${card.id}: default launch plan must omit --ssd-cache-dir`);
      assert.equal(plan.env.SM75_SSD_CACHE_DIR, undefined, `${card.id}: default launch plan must omit SM75_SSD_CACHE_DIR`);
      const preview = rules.formatSm75RtPreview(prof);
      assert.equal(readArg(preview, "--kv-cache-dtype"), "fp8", `${card.id}: CLI preview must default to --kv-cache-dtype fp8`);
      assert.equal(readArg(preview, "--ssd-cache-dir"), null, `${card.id}: default CLI preview must omit --ssd-cache-dir`);
    }

    for (const cardId of [Q4_LONG_ID, Q4_MULTI_ID, MUSE_LONG_ID, MUSE_MULTI_ID]) {
      const nv = rules.resolveCard(templates, cardId, {kv: "nvfp4"});
      assert.strictEqual(rules.validateCard(nv), nv);
      const nvPlan = adapter.buildSm75RtLaunchPlan(nv, {bin: "/usr/local/bin/sm75-rt"});
      assert.equal(readArg(nvPlan.args, "--kv-cache-dtype"), "nvfp4", `${cardId}: optional nvfp4 KV must emit --kv-cache-dtype nvfp4`);
    }
    for (const museId of [MUSE_LONG_ID, MUSE_MULTI_ID]) {
      const mDef = rules.resolveCard(templates, museId);
      assert.equal(rules.selectionOf(mDef).method, "none", `${museId}: default spec method must be none (OFF)`);
      const mDflash = rules.resolveCard(templates, museId, {method: "dflash"});
      assert.equal(rules.selectionOf(mDflash).draftTokens, 7, `${museId}: DFlash2 must default to 7 draft tokens`);
    }
    // Telemetry & harness-config regression: dot-IDs (muse-glimmer-1.5-30b-*) valid in Telemetry + DSH input filtered to text/image only
    const {Telemetry} = await importAbs(TELEMETRY_PATH);
    const {managedHarnessConfig} = await importAbs(path.join(CONSOLE_DIR, "harness-config.mjs"));
    const tmpTelDir = fs.mkdtempSync(path.join(os.tmpdir(), "sm75-dotid-tel-"));
    try {
      const t = new Telemetry(tmpTelDir);
      assert.ok(t.file(MUSE_LONG_ID).endsWith(`${MUSE_LONG_ID}.json`));
      assert.throws(() => t.file("../evil"), /invalid telemetry id/);
      assert.throws(() => t.file("bad."), /invalid telemetry id/);
    } finally {
      fs.rmSync(tmpTelDir, {recursive: true, force: true});
    }
    const q4Harness = managedHarnessConfig(rules.resolveCard(templates, Q4_LONG_ID));
    assert.ok(
      q4Harness.provider.models[0].input.every((m) => m === "text" || m === "image"),
      `DSH llm-pi-ai provider input must only contain text/image, got ${JSON.stringify(q4Harness.provider.models[0].input)}`,
    );
    for (const q38Id of [Q38_LONG_ID, Q38_MULTI_ID]) {
      assert.ok(rules.conflict(q38Id, {kv: "nvfp4"}), `${q38Id}: Qwen3.8 must reject nvfp4 KV`);
      assert.throws(() => rules.resolveCard(templates, q38Id, {kv: "nvfp4"}));
    }
  });
});

// =============================================================================
// Suite 4: 7 L3 SSD Prometheus Telemetry Metrics Parsing (`C-107`)
// =============================================================================
describe("Suite 4: 7 L3 SSD Prometheus metrics parsing in telemetry.mjs", () => {
  test("extracts exact numeric values for all 7 sm75_ssd_kv_* gauges and counters", async () => {
    const telemetryMod = await importAbs(TELEMETRY_PATH);
    const {metrics, Telemetry} = telemetryMod;
    const telemetrySrc = fs.readFileSync(TELEMETRY_PATH, "utf8");
    for (const name of SSD_KV_METRIC_NAMES) {
      assert.ok(telemetrySrc.includes(name), `telemetry.mjs must declare metric ${name}`);
    }

    const now = 1800000000000;
    const promLines = [
      'vllm:num_requests_running{engine="0",model_name="Qwen4"} 1',
      'vllm:num_requests_waiting{engine="0",model_name="Qwen4"} 0',
      'vllm:kv_cache_usage_perc{engine="0",model_name="Qwen4"} 0.35',
      'sm75_rt_info{arch="qwen4_moe_35b_a3b",engine="0",metrics_version="3",version="v0.2.2.0-ultra"} 1',
      ...Object.entries(SSD_KV_METRIC_FIXTURES).flatMap(([name, val]) => [
        `# HELP ${name} L3 V5 SSD KV metric`,
        `# TYPE ${name} ${name.endsWith("_total") ? "counter" : "gauge"}`,
        `${name}{engine="0",model_name="Qwen4"} ${val}`,
      ]),
    ].join("\n");

    const parsed = metrics.parsePrometheus(promLines);
    for (const [name, expected] of Object.entries(SSD_KV_METRIC_FIXTURES)) {
      assert.ok(Array.isArray(parsed[name]) && parsed[name].length === 1, `parsePrometheus missing ${name}`);
      assert.equal(parsed[name][0].value, expected, `parsePrometheus value mismatch for ${name}`);
    }

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "sm75-v0220-ssd-tel-"));
    try {
      const tel = new Telemetry(tmpDir);
      const obs = tel.observe("qwen4-ssd-v0220", promLines, now);
      for (const [name, expected] of Object.entries(SSD_KV_METRIC_FIXTURES)) {
        assert.ok(Array.isArray(obs.m[name]) && obs.m[name].length === 1, `Telemetry.observe dropped ${name}`);
        assert.equal(obs.m[name][0].value, expected, `Telemetry.observe value mismatch for ${name}`);
      }

      // Check optional high-level summary helper if exported by telemetry.mjs.
      const ssdSummary = typeof telemetryMod.summarizeSsdKv === "function"
        ? telemetryMod.summarizeSsdKv(obs.m)
        : typeof telemetryMod.summarizeV0220 === "function"
          ? telemetryMod.summarizeV0220(obs.m)?.ssd_kv ?? telemetryMod.summarizeV0220(obs.m)
          : telemetryMod.summarizeV030?.(obs.m)?.ssd_kv ?? null;
      if (ssdSummary) {
        assert.equal(pickSummaryMetric(ssdSummary, ["used_bytes", "usedBytes"]), SSD_KV_METRIC_FIXTURES.sm75_ssd_kv_used_bytes);
        assert.equal(pickSummaryMetric(ssdSummary, ["quota_bytes", "quotaBytes"]), SSD_KV_METRIC_FIXTURES.sm75_ssd_kv_quota_bytes);
        assert.equal(pickSummaryMetric(ssdSummary, ["restore_bytes_total", "restoreBytesTotal", "restoreBytes"]), SSD_KV_METRIC_FIXTURES.sm75_ssd_kv_restore_bytes_total);
        assert.equal(pickSummaryMetric(ssdSummary, ["restore_mib_per_s", "restoreMibPerS", "restoreMiBps"]), SSD_KV_METRIC_FIXTURES.sm75_ssd_kv_restore_mib_per_s);
        assert.equal(pickSummaryMetric(ssdSummary, ["hit_tokens_total", "hitTokensTotal", "hitTokens"]), SSD_KV_METRIC_FIXTURES.sm75_ssd_kv_hit_tokens_total);
        assert.equal(pickSummaryMetric(ssdSummary, ["skipped_quota_total", "skippedQuotaTotal", "skippedQuota"]), SSD_KV_METRIC_FIXTURES.sm75_ssd_kv_skipped_quota_total);
        assert.equal(pickSummaryMetric(ssdSummary, ["d2_defer_timeouts_total", "d2DeferTimeoutsTotal", "d2DeferTimeouts"]), SSD_KV_METRIC_FIXTURES.sm75_ssd_kv_d2_defer_timeouts_total);
      }

      // Zero-valued payload must preserve exact numeric 0 without NaN or null.
      const zeroProm = [
        'vllm:num_requests_running{engine="0",model_name="Qwen4"} 0',
        ...SSD_KV_METRIC_NAMES.map((name) => `${name}{engine="0",model_name="Qwen4"} 0`),
      ].join("\n");
      const zeroObs = tel.observe("qwen4-ssd-zero", zeroProm, now + 1000);
      for (const name of SSD_KV_METRIC_NAMES) {
        assert.equal(zeroObs.m[name]?.[0]?.value, 0, `zero value lost for ${name}`);
      }
    } finally {
      await new Promise((r) => setTimeout(r, 30));
      fs.rmSync(tmpDir, {recursive: true, force: true, maxRetries: 5, retryDelay: 25});
    }
  });
});

// =============================================================================
// Suite 5: No Clutter Guard (`C-107`)
// =============================================================================
describe("Suite 5: no clutter guard on UI cards and advanced drawer", () => {
  test("PAIR_SPLIT_KV, zstd, pinned_slots, and read_threads are never exposed as raw UI knobs", async () => {
    const {mountCards} = await importAbs(CARD_UI_PATH);
    const {CARDS, resolveCard} = await importAbs(CARD_RULES_PATH);
    const templates = loadAllTemplates();
    const base = CARDS.map((c) => resolveCard(templates, c.id));

    const view = renderCardDom(mountCards, templates, base, Q4_MULTI_ID);
    await view.init();
    const html = view.root.innerHTML;
    const panelStart = html.indexOf('<div class="rc-panel');
    assert.ok(panelStart > 0, "expected rendered scenario panel");
    const cardFaceHtml = html.slice(0, panelStart);
    const advStart = html.indexOf('<details class="rc-adv"');
    const advEnd = html.indexOf("</details>", advStart);
    assert.ok(advStart > 0 && advEnd > advStart, "expected collapsed advanced drawer .rc-adv");
    const advHtml = html.slice(advStart, advEnd);

    // 6 card faces remain completely clean (no inputs/selects/new advanced knobs).
    assert.equal((cardFaceHtml.match(/<article\b[^>]*class="[^"]*\brc-card\b[^"]*"[^>]*\bdata-card=/g) || []).length, 6);
    assert.ok(!cardFaceHtml.includes("<input"), "card faces must not contain <input>");
    assert.ok(!cardFaceHtml.includes("<select"), "card faces must not contain <select>");
    for (const field of FROZEN_V0220_CONTROLS) {
      assert.ok(!cardFaceHtml.includes(field), `card face must not leak advanced field ${field}`);
      assert.ok(advHtml.includes(`data-field="${field}"`), `advanced drawer .rc-adv must expose data-field="${field}"`);
    }

    // Forbidden internal/clutter knobs must not be exposed as UI controls or data-fields.
    const cardUiSrc = fs.readFileSync(CARD_UI_PATH, "utf8");
    const fieldMatches = [...html.matchAll(/data-field=["']([^"']+)["']/gi)].map((m) => m[1]);
    for (const knob of FORBIDDEN_CLUTTER_KNOBS) {
      const re = new RegExp(knob, "i");
      assert.ok(!fieldMatches.some((f) => re.test(f)), `forbidden clutter knob exposed as data-field: ${knob}`);
      assert.ok(!re.test(cardFaceHtml), `forbidden clutter knob leaked to card face: ${knob}`);
      assert.ok(!re.test(advHtml), `forbidden clutter knob leaked to advanced drawer: ${knob}`);
      const capBlock = cardUiSrc.match(/const captions\s*=\s*\{[\s\S]*?\};/)?.[0] || "";
      assert.ok(!re.test(capBlock), `forbidden clutter knob must not appear in card-ui.js captions: ${knob}`);
    }
  });
});

// =============================================================================
// Suite 6: docker/v0.1.8/ Zero-Intrusion Check
// =============================================================================
describe("Suite 6: docker/v0.1.8/ zero-intrusion guard", () => {
  test("rt/ultra modules and Dockerfile.rt-ultra never reference or mutate legacy docker/v0.1.8/", () => {
    const files = walkFiles(ULTRA_ROOT, [".mjs", ".js", ".json", ".sh", ".html", ".css", ".md"]);
    if (fs.existsSync(DOCKERFILE_ULTRA)) files.push(DOCKERFILE_ULTRA);
    assert.ok(files.length > 0, "expected files under rt/ultra/");
    for (const file of files) {
      const content = fs.readFileSync(file, "utf8");
      assert.ok(
        !content.toLowerCase().includes(FORBIDDEN_LEGACY_DOCKER_TOKEN),
        `Forbidden reference to ${FORBIDDEN_LEGACY_DOCKER_TOKEN} found in ${file}`,
      );
      if (/\.(?:m?js)$/.test(file)) {
        assert.ok(
          !/\b(?:writeFile|writeFileSync|appendFile|appendFileSync|unlink|unlinkSync|rm|rmSync|mkdir|mkdirSync)\s*\([^)]*v0\.1\.8/i.test(content),
          `Forbidden mutation targeting v0.1.8 found in ${file}`,
        );
      }
    }
  });
});
