#!/usr/bin/env node
// VLLM-SM75-RT v0.2.2-beta12 Offline Static Contract Gate (L0, <2s)
// Verifies startup reliability, unified 3-tier KV UI, [DFlash2 | MTP] quick-toggle,
// .sm75pack v3 governance UI, and forbidden-jargon / pure-LF / privacy invariants.

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const WEB_UI_ROOT = path.resolve(__dirname, '..');
const RT_ROOT = path.resolve(WEB_UI_ROOT, '..', '..');
const WEB_SRC = path.join(WEB_UI_ROOT, 'src');
const CONSOLE_SRC = path.join(RT_ROOT, 'crates', 'sm75-console', 'src');

const FILES = {
  modelsView: path.join(WEB_SRC, 'views', 'ModelsView.tsx'),
  monitorView: path.join(WEB_SRC, 'views', 'MonitorView.tsx'),
  settingsView: path.join(WEB_SRC, 'views', 'SettingsView.tsx'),
  cacheEngineStrip: path.join(WEB_SRC, 'components', 'monitor', 'CacheEngineStrip.tsx'),
  rtParamDrawer: path.join(WEB_SRC, 'components', 'RtParamDrawer.tsx'),
  appContext: path.join(WEB_SRC, 'state', 'AppContext.tsx'),
  apiTypes: path.join(WEB_SRC, 'api', 'types.ts'),
  componentsCss: path.join(WEB_SRC, 'styles', 'components.css'),
  supervisorRs: path.join(CONSOLE_SRC, 'supervisor.rs'),
  modelsRs: path.join(CONSOLE_SRC, 'models.rs'),
  routesRs: path.join(CONSOLE_SRC, 'routes.rs'),
  rtSchemaRs: path.join(CONSOLE_SRC, 'rt_schema.rs'),
  tuningRs: path.join(RT_ROOT, 'crates', 'sm75-core', 'src', 'tuning.rs'),
  telemetryRs: path.join(CONSOLE_SRC, 'telemetry.rs'),
  dbRs: path.join(CONSOLE_SRC, 'db.rs'),
  mainRs: path.join(CONSOLE_SRC, 'main.rs'),
  rtReadme: path.join(RT_ROOT, 'README.md'),
};

function readText(p) {
  return fs.readFileSync(p, 'utf8');
}

function assertPureLf(p) {
  const buf = fs.readFileSync(p);
  let cr = 0;
  for (let i = 0; i < buf.length; i += 1) {
    if (buf[i] === 0x0d) cr += 1;
  }
  assert.equal(cr, 0, `${path.relative(RT_ROOT, p)} must be pure LF (found ${cr} CR bytes)`);
}

test('1. Pure LF (CR=0) and zero private LAN IPs across beta12 Console/UI files', () => {
  const privateIpRx = /\b10\.76\.6\.\d+\b|\b192\.168\.\d+\.\d+\b/;
  for (const fp of Object.values(FILES)) {
    assert.ok(fs.existsSync(fp), `Missing file: ${fp}`);
    assertPureLf(fp);
    const src = readText(fp);
    assert.ok(
      !privateIpRx.test(src),
      `${path.relative(RT_ROOT, fp)} must not contain private LAN IP addresses`,
    );
  }
});

test('2. ModelsView startup failure banner + AppContext SSE error toast', () => {
  const mv = readText(FILES.modelsView);
  const ctx = readText(FILES.appContext);

  assert.ok(mv.includes('data-testid="models-startup-error-banner"'), 'inline failure banner required');
  assert.ok(mv.includes('runtime.errorTail'), 'stderr tail expandable panel required');
  assert.ok(mv.includes('data-testid="models-error-logs-btn"'), 'quick log action required');
  assert.ok(mv.includes('data-testid="models-error-edit-btn"'), 'quick edit-config action required');
  assert.ok(mv.includes('引擎启动失败'), 'runtime-bar must show failure title instead of idle');

  assert.ok(ctx.includes('prevRuntimePhaseRef'), 'AppContext must track previous SSE runtime phase');
  assert.ok(ctx.includes("data.phase === 'failed'"), 'AppContext must toast on transition to failed');
});

test('3. ModelsView mutually-exclusive [ DFlash2 | MTP ] quick-toggle + Drawer sync', () => {
  const mv = readText(FILES.modelsView);
  const dr = readText(FILES.rtParamDrawer);

  // Symmetric spec row directly below precision row
  assert.ok(mv.includes('data-testid={`spec-row-${p.id}`}'), 'spec-row testid missing');
  assert.ok(mv.includes('data-testid={`spec-btn-${p.id}-dflash2`}'), 'DFlash2 toggle button missing');
  assert.ok(mv.includes('data-testid={`spec-btn-${p.id}-mtp`}'), 'MTP toggle button missing');
  assert.ok(mv.includes('DFlash2 · ${dflashSteps}步'), 'active DFlash2 button must display step count');
  assert.ok(mv.includes('MTP · ${mtpSteps}步'), 'active MTP button must display step count');

  // Double-click active -> OFF, Muse disables MTP, duplicate top static chip removed
  assert.ok(mv.includes("const target: QuickSpecTarget = current === clicked ? 'off' : clicked"), 'click active must turn both OFF');
  assert.ok(mv.includes('disabled={precisionDisabled || isMuse}'), 'Muse must disable MTP button');
  assert.ok(mv.includes('MUSE_MTP_DISABLED_TOOLTIP'), 'Muse disabled MTP tooltip required');
  assert.ok(!mv.includes('fmtSpecLabel(cfg.spec_method'), 'duplicate top static spec chip must be removed');

  // Local draft auto-discovery + fail-closed Drawer handoff + unified reload
  assert.ok(mv.includes('detectedDraftModelsByArch'), 'ModelsView must consume detectedDraftModelsByArch');
  assert.ok(mv.includes("setDrawerFocusKey('draft_model')"), 'empty draft_model must fail-closed to Drawer draft_model');
  assert.ok(mv.includes("setDrawerInitialSpec('dflash2')"), 'Drawer handoff must pre-select dflash2');
  assert.ok(mv.includes('runningPendingReload'), 'unified precision+spec pending reload state required');
  assert.ok(mv.includes('data-testid={`spec-reload-badge-${p.id}`}'), 'spec pending reload badge required');
  assert.ok(mv.includes('data-testid={`reload-precision-btn-${p.id}`}'), 'reload button selector compat preserved');

  // RtParamDrawer bidirectional sync + 3-tier KV + DP P2P
  assert.ok(dr.includes('initialFocusKey'), 'RtParamDrawer must accept initialFocusKey');
  assert.ok(dr.includes('initialSpecMethod'), 'RtParamDrawer must accept initialSpecMethod');
  assert.ok(dr.includes("'kv_offload_mode'"), 'RtParamDrawer must include kv_offload_mode');
  assert.ok(dr.includes("'dp_kv_p2p'"), 'RtParamDrawer must include dp_kv_p2p');
  assert.ok(dr.includes('isRetiredLegacyCacheKey'), 'RtParamDrawer must filter retired legacy Pool3/Premix/interval knobs');
  assert.ok(!dr.includes("cli: '--pool3-max-slots'"), 'RtParamDrawer fallback params must not re-inject legacy pool3_max_slots');
  assert.ok(!dr.includes("cli: '--enable-premix-l2'"), 'RtParamDrawer fallback params must not re-inject legacy enable_premix_l2');
});

test('4. CacheEngineStrip clean 3-tier cards, DP sharing pill, and zero forbidden jargon', () => {
  const ce = readText(FILES.cacheEngineStrip);

  assert.ok(ce.includes('L1 显存缓存'), 'L1 GPU card title required');
  assert.ok(ce.includes('L2 主机内存缓存'), 'L2 Host RAM card title required');
  assert.ok(ce.includes('L3 NVMe SSD 缓存'), 'L3 NVMe SSD card title required');
  assert.ok(ce.includes('data-testid="cache-dp-sharing-pill"'), 'compact DP sharing pill required');
  assert.ok(ce.includes('l1HotMirroredEvictions'), 'honest L1HotMirrored 0-D2H telemetry required');

  const forbidden = ['Pool3', 'Premix', 'Spill Ratio', '外部前缀命中', 'pool3BytesPerRank', '.sm75pack'];
  for (const term of forbidden) {
    assert.ok(!ce.includes(term), `CacheEngineStrip.tsx must NOT contain forbidden term "${term}"`);
  }
});

test('5. SettingsView .sm75pack v3 governance UI (quota mode, orphan locks, model/precision badges)', () => {
  const sv = readText(FILES.settingsView);

  assert.ok(sv.includes('data-testid="pack-cache-quota-mode"'), 'pack quota mode selector required');
  assert.ok(sv.includes('data-testid="pack-cache-quota-bar"'), 'pack quota progress bar required');
  assert.ok(sv.includes('data-testid="pack-cache-orphan-locks"'), 'orphanLockCount chip required');
  assert.ok(sv.includes('data-testid="pack-cache-prune-residuals-btn"'), 'clean residuals (.tmp/.lock) button required');
  assert.ok(sv.includes('g.modelName'), 'readable modelName column required');
  assert.ok(sv.includes('g.precisionMode'), 'readable precisionMode badge required');
  assert.ok(sv.includes('g.hasMtpSidecar'), 'MTP sidecar badge required');
});

test('6. Console Rust startup hardening, draft discovery, and 3-tier KV contracts', () => {
  const sup = readText(FILES.supervisorRs);
  const mod = readText(FILES.modelsRs);
  const sch = readText(FILES.rtSchemaRs);
  const tel = readText(FILES.telemetryRs);

  assert.ok(sup.includes('EARLY_EXIT_LOG_DRAIN_MS'), 'supervisor must drain stderr readers on early exit');
  assert.ok(sup.includes('is_scrubbed_control_plane_env'), 'supervisor must scrub SM75_CONSOLE_*/SM75_DSH_* from child env');
  assert.ok(sup.includes('validate_live_gpu_topology'), 'supervisor must pre-flight live visible GPU count & indices');
  assert.ok(sup.includes('validate_profile_preflight_paths'), 'supervisor must pre-flight model_path & dflash2 draft_model');
  assert.ok(
    !sup.includes('if prof.visible_gpus < fallback_gpus'),
    'supervisor MUST NOT upward-clamp visible_gpus when a GPU drops off the bus',
  );

  assert.ok(mod.includes('pub fn discover_matching_draft_models'), 'models.rs must export draft auto-discovery');
  assert.ok(sch.includes('--kv-offloading-size'), 'rt_schema.rs must emit canonical --kv-offloading-size');
  assert.ok(sch.includes('--dp-kv-p2p'), 'rt_schema.rs must emit --dp-kv-p2p');
  assert.ok(tel.includes('pub struct DpSharingSnapshot'), 'telemetry.rs must surface DpSharingSnapshot');
  assert.ok(tel.includes('sm75_l2_kv_ops_'), 'telemetry.rs must retain sm75_l2_kv_ops_* metrics');
  assert.ok(tel.includes('sm75_dp_'), 'telemetry.rs must retain sm75_dp_* metrics');
});

test('7. Single ON/OFF 极速 INT8 quick-toggle (zero 质量 FP16 card button) & native Qwen3.8-FP8 default', () => {
  const mv = readText(FILES.modelsView);
  const dr = readText(FILES.rtParamDrawer);
  const sch = readText(FILES.rtSchemaRs);
  const tun = readText(FILES.tuningRs);
  const css = readText(FILES.componentsCss);

  // ModelsView: single ON/OFF toggle button, zero 质量 FP16 button, zero legacy Qwen3.8-FP8 OOM guard
  assert.ok(mv.includes('data-testid={`precision-btn-${p.id}-int8_speed`}'), 'single INT8 toggle testid required');
  assert.ok(mv.includes("isInt8Speed ? '极速 INT8 · 开' : '极速 INT8'"), 'active INT8 toggle must show · 开');
  assert.ok(
    mv.includes("inferPrecisionMode(p.rtConfig) === 'int8_speed' ? 'fp16_quality' : 'int8_speed'"),
    'clicking active INT8 toggle must turn OFF to fp16_quality',
  );
  assert.ok(!mv.includes('precision-btn-${p.id}-fp16_quality'), 'ModelsView must NOT render a 质量 FP16 button');
  assert.ok(!mv.includes('质量 FP16'), 'ModelsView must NOT contain stale 质量 FP16 label');
  assert.ok(!mv.includes('isQwen38Fp8Tight16g'), 'ModelsView must delete legacy Qwen3.8-FP8 16G OOM patchwork');
  assert.ok(mv.includes('precision-locked-${p.id}'), 'Muse native NVFP4 lock chip must be preserved');
  assert.ok(css.includes('.precision-seg-btn.precision-toggle-btn.active'), 'active single toggle must keep pointer cursor');

  // RtParamDrawer: single ON/OFF toggle + custom reset button, zero legacy OOM guard
  assert.ok(dr.includes('data-testid="rt-precision-btn-int8_speed"'), 'Drawer INT8 toggle testid required');
  assert.ok(
    dr.includes("effectivePrecisionMode === 'int8_speed' ? '极速 INT8 · 开' : '极速 INT8'"),
    'Drawer active INT8 toggle must show · 开',
  );
  assert.ok(dr.includes('恢复原生默认'), 'Drawer custom state must offer 1-click reset to native default');
  assert.ok(!dr.includes('<span>质量 FP16</span>'), 'Drawer must NOT render a 质量 FP16 pill button');
  assert.ok(!dr.includes('qwen38Fp8OomGuardActive'), 'Drawer must delete legacy qwen38Fp8OomGuardActive patchwork');

  // SSOT & Console: native Qwen3.8-FP8 default, zero 21.95 GiB FP16 bloat, zero qwen38_fp8_fp16_warn, SCHEMA_HASH preserved
  assert.ok(
    tun.includes('pub const SCHEMA_HASH: &str = "c701-v022-beta11-int8v2-ssot-20261231";'),
    'SCHEMA_HASH must remain unchanged',
  );
  assert.ok(
    tun.includes('(ModelArch::Qwen38Dense27B, QuantScheme::Fp8, DenseQuantMode::Fp16) => 0.0,'),
    'tuning.rs must zero out legacy 21.95 GiB Qwen3.8-FP8 dequant delta',
  );
  assert.ok(!tun.includes('21.95 / tp_f'), 'tuning.rs must remove legacy 21.95 GiB Qwen3.8-FP8 bloat');
  assert.ok(!sch.includes('qwen38_fp8_fp16_warn'), 'rt_schema.rs must delete legacy qwen38_fp8_fp16_warn');
  assert.ok(!sch.includes('自动启用防 OOM'), 'rt_schema.rs must remove stale Qwen3.8-FP8 OOM guard copy');
});
