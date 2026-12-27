import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {assertHarnessVersion} from './apply-branding.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const BROWSER_PUBLIC_MODULES = [
  'card-rules.mjs',
  'card-ui.js',
  'context-config.js',
  'live-summary.js',
  'app.js',
];
const V0220_REQUIRED_FIELDS = Object.freeze([
  'ssdCacheDir',
  'ssdCacheMaxGb',
  'pleRamMode',
  'prefillChunkMode',
  'visionResidencyMode',
  'imageEmbedCacheMb',
]);
const V0220_SSD_KV_METRICS = Object.freeze([
  'sm75_ssd_kv_used_bytes',
  'sm75_ssd_kv_quota_bytes',
  'sm75_ssd_kv_restore_bytes_total',
  'sm75_ssd_kv_restore_mib_per_s',
  'sm75_ssd_kv_hit_tokens_total',
  'sm75_ssd_kv_skipped_quota_total',
  'sm75_ssd_kv_d2_defer_timeouts_total',
]);
const FORBIDDEN_CLUTTER_KNOBS = Object.freeze([
  'PAIR_SPLIT_KV',
  'zstd',
  'pinned_slots',
  'read_threads',
]);
const LEGACY_DOCKER_TOKEN = ['docker', 'v0.1.8'].join('/');
const FORBIDDEN_UI_COPY = Object.freeze([
  'Pure-Rust',
  '纯 Rust',
  'Pure-RT',
  'Rust + AOT CUDA',
  'SM75 全栈性能优化已默认开启',
  'C-107',
  'v0.2.2.0',
  'v0.2.1-beta3',
  'v0.2.1-beta4',
]);
const V021B4_REQUIRED_FIELDS = Object.freeze([
  'maxImagesPerPrompt',
  'maxVideosPerPrompt',
  'videoFps',
  'videoMaxFrames',
]);

function sha256Hex(buffer) {
  return crypto.createHash('sha256').update(buffer).digest('hex');
}

export function verifyConsolePublicModules(consoleDir = here) {
  const publicDir = path.join(consoleDir, 'public');
  if (!fs.existsSync(publicDir)) return {checked: 0, failed: 0};
  const entries = fs.readdirSync(publicDir)
    .filter(name => /\.(?:m?js)$/.test(name))
    .sort();
  let checked = 0;
  const errors = [];
  for (const name of entries) {
    const file = path.join(publicDir, name);
    checked++;
    const source = fs.readFileSync(file, 'utf8');
    if (source.includes('\r')) {
      errors.push(`${name}: contains CR bytes (must be pure LF)`);
    }
    if (/(?:from\s+['"]node:|import\s*\(\s*['"]node:|require\s*\(\s*['"]node:)/.test(source)) {
      errors.push(`${name}: browser module must not import node:* built-ins`);
    }
    if (source.toLowerCase().includes(LEGACY_DOCKER_TOKEN)) {
      errors.push(`${name}: forbidden reference to legacy ${LEGACY_DOCKER_TOKEN}`);
    }
    const result = spawnSync(process.execPath, ['--check', file], {encoding: 'utf8'});
    if (result.status !== 0) {
      errors.push(`${name}: ` + (result.error?.message || result.stderr.slice(-500)));
    }
  }
  for (const required of BROWSER_PUBLIC_MODULES) {
    if (!entries.includes(required)) {
      errors.push(`${required}: required console public module missing`);
    }
  }
  const rulesFile = path.join(publicDir, 'card-rules.mjs');
  if (fs.existsSync(rulesFile)) {
    const rulesSource = fs.readFileSync(rulesFile, 'utf8');
    if (!/muse[-_]?glimmer/i.test(rulesSource)) {
      errors.push('card-rules.mjs: missing Muse-Glimmer card rule definitions');
    }
    for (const field of V0220_REQUIRED_FIELDS) {
      if (!rulesSource.includes(field)) {
        errors.push(`card-rules.mjs: missing v0.2.1 field ${field}`);
      }
    }
    for (const field of V021B4_REQUIRED_FIELDS) {
      if (!rulesSource.includes(field)) {
        errors.push(`card-rules.mjs: missing v0.2.1 multimodal field ${field}`);
      }
    }
  }
  const cardUiFile = path.join(publicDir, 'card-ui.js');
  if (fs.existsSync(cardUiFile)) {
    const uiSource = fs.readFileSync(cardUiFile, 'utf8');
    const dataFields = [...uiSource.matchAll(/data-field=["']([^"']+)["']/gi)].map(m => m[1]);
    const capBlock = uiSource.match(/const captions\s*=\s*\{[\s\S]*?\};/)?.[0] || '';
    for (const knob of FORBIDDEN_CLUTTER_KNOBS) {
      const re = new RegExp(knob, 'i');
      if (dataFields.some(f => re.test(f)) || re.test(capBlock)) {
        errors.push(`card-ui.js: forbidden clutter knob exposed in UI: ${knob}`);
      }
    }
  }
  const hygieneTargets = [...new Set([...entries, 'index.html'])];
  for (const name of hygieneTargets) {
    const file = path.join(publicDir, name);
    if (!fs.existsSync(file)) continue;
    const text = fs.readFileSync(file, 'utf8');
    if (name.endsWith('.html')) {
      if (text.includes('\r')) {
        errors.push(`${name}: contains CR bytes (must be pure LF)`);
      }
      if (text.toLowerCase().includes(LEGACY_DOCKER_TOKEN)) {
        errors.push(`${name}: forbidden reference to legacy ${LEGACY_DOCKER_TOKEN}`);
      }
    }
    for (const banned of FORBIDDEN_UI_COPY) {
      if (text.includes(banned)) {
        errors.push(`${name}: forbidden stale UI copy "${banned}"`);
      }
    }
  }
  const telemetryFile = path.join(consoleDir, 'telemetry.mjs');
  if (fs.existsSync(telemetryFile)) {
    const telemetrySource = fs.readFileSync(telemetryFile, 'utf8');
    if (telemetrySource.includes('\r')) {
      errors.push('telemetry.mjs: contains CR bytes (must be pure LF)');
    }
    if (telemetrySource.toLowerCase().includes(LEGACY_DOCKER_TOKEN)) {
      errors.push(`telemetry.mjs: forbidden reference to legacy ${LEGACY_DOCKER_TOKEN}`);
    }
    for (const metricName of V0220_SSD_KV_METRICS) {
      if (!telemetrySource.includes(metricName)) {
        errors.push(`telemetry.mjs: missing v0.2.1 L3 SSD metric ${metricName}`);
      }
    }
    const result = spawnSync(process.execPath, ['--check', telemetryFile], {encoding: 'utf8'});
    if (result.status !== 0) {
      errors.push('telemetry.mjs: ' + (result.error?.message || result.stderr.slice(-500)));
    }
  }
  const consoleAdapter = path.join(consoleDir, 'dual_engine_adapter.mjs');
  const rootAdapter = path.resolve(consoleDir, '../../dual_engine_adapter.mjs');
  if (fs.existsSync(consoleAdapter) && fs.existsSync(rootAdapter)) {
    const consoleBuf = fs.readFileSync(consoleAdapter);
    const rootBuf = fs.readFileSync(rootAdapter);
    if (consoleBuf.includes(0x0d)) errors.push('console/dual_engine_adapter.mjs: contains CR bytes (must be pure LF)');
    if (rootBuf.includes(0x0d)) errors.push('dual_engine_adapter.mjs: contains CR bytes (must be pure LF)');
    if (sha256Hex(consoleBuf) !== sha256Hex(rootBuf)) {
      errors.push('dual_engine_adapter.mjs: SHA-256 mismatch between root and console copies');
    }
    if (rootBuf.toString('utf8').toLowerCase().includes(LEGACY_DOCKER_TOKEN)) {
      errors.push(`dual_engine_adapter.mjs: forbidden reference to legacy ${LEGACY_DOCKER_TOKEN}`);
    }
  }
  if (!checked) throw Error('No console public modules found for syntax validation');
  if (errors.length) throw Error('Invalid console public modules:\n' + errors.join('\n'));
  return {checked, failed: 0};
}

export function verifyClientBundles(base = '/opt/harness/node_modules', options = {}) {
  const scope = path.join(base, '@deepseek-ai');
  // Only these custom packages publish a DSH browser module. sm75-workbench
  // is server-only; a remaining client file still receives the syntax check.
  const customClients = ['sm75-brand', 'dsh-watcher'];
  if (fs.existsSync(path.join(scope, 'dsh/package.json'))) {
    assertHarnessVersion(base);
    for (const name of customClients) {
      const directory = path.join(base, name);
      const manifest = JSON.parse(fs.readFileSync(path.join(directory, 'package.json'), 'utf8'));
      const source = fs.readFileSync(path.join(directory, 'lib/client.js'), 'utf8');
      const moduleId = source.match(/\bid:\s*["']([^"']+)["']/)?.[1];
      if (manifest.name !== name || moduleId !== name)
        throw Error(`Custom client module identity mismatch: ${name}`);
    }
  }
  const packages = fs.readdirSync(scope).map(name => '@deepseek-ai/' + name)
    .concat(['sm75-workbench', ...customClients]);
  let checked = 0;
  const errors = [];
  for (const name of packages) {
    const file = ['lib/client.js', 'client.js'].map(p => path.join(base, name, p))
      .find(p => fs.existsSync(p));
    if (!file) continue;
    checked++;
    const result = spawnSync(process.execPath, ['--check', file], {encoding: 'utf8'});
    if (result.status !== 0) errors.push(name + ': ' + (result.error?.message || result.stderr.slice(-500)));
  }
  if (!checked) throw Error('No client bundles found for syntax validation');
  if (errors.length) throw Error('Invalid client bundles:\n' + errors.join('\n'));
  const consoleDir = options.consoleDir ?? here;
  const publicResult = options.checkPublicModules !== false && fs.existsSync(path.join(consoleDir, 'public'))
    ? verifyConsolePublicModules(consoleDir)
    : {checked: 0, failed: 0};
  return {checked, failed: 0, publicChecked: publicResult.checked};
}

if (process.argv[1] && fs.existsSync(process.argv[1]) && fs.realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  if (process.argv[2] === '--public-only') {
    console.log(JSON.stringify(verifyConsolePublicModules(process.argv[3] ? path.resolve(process.argv[3]) : here)));
  } else {
    console.log(JSON.stringify(verifyClientBundles(process.argv[2])));
  }
}
