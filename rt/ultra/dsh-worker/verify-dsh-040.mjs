#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Non-brittle build-time verification for @deepseek-ai/dsh@0.4.0-rc.2, custom plugins,
// and launch-worker.mjs --dry-run (zero compiled-bundle SHA-256 pinning).

import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import {fileURLToPath, pathToFileURL} from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const EXPECTED_DSH_VERSION = process.env.DSH_VERSION || '0.4.0-rc.2';
const REMOVED_LEGACY_PACKAGES = Object.freeze([
  '@deepseek-ai/dsh-agent-tool-presentation',
  '@deepseek-ai/dsh-experimental-ralph-bundle',
  '@deepseek-ai/dsh-tool-workflow',
  '@deepseek-ai/dsh-workflow-ptc',
]);
const OPTIONAL_040_PACKAGES = Object.freeze([
  '@deepseek-ai/dsh-progress-updates',
  '@deepseek-ai/dsh-session-persistence-sqlite',
  '@deepseek-ai/dsh-session-auto-resume',
  '@deepseek-ai/dsh-timeline',
  '@deepseek-ai/dsh-client-ui-exec-host',
  '@deepseek-ai/dsh-client-ui-connectors',
]);
const REQUIRED_PLUGINS = Object.freeze(['sm75-brand', 'sm75-workbench', 'sm75-workspace-tools']);

function nodeVersionSupported(versionText) {
  const parts = String(versionText).replace(/^v/, '').split('.').map(n => Number(n));
  if (parts.length < 3 || parts.some(n => !Number.isFinite(n))) return false;
  const [maj, min, pat] = parts;
  if (maj === 24) return min > 22 || (min === 22 && pat >= 3);
  if (maj >= 26) return maj > 26 || min > 13 || (min === 13 && pat >= 1);
  return false;
}

function collectJsFiles(dir, out = []) {
  for (const entry of fs.readdirSync(dir, {withFileTypes: true})) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) collectJsFiles(full, out);
    else if (entry.isFile() && /\.(?:m?js)$/.test(entry.name)) out.push(full);
  }
  return out;
}

function checkSyntaxAndLf(file) {
  const buf = fs.readFileSync(file);
  if (buf.includes(0x0d)) {
    throw new Error(`${file}: contains CR bytes (must be pure LF)`);
  }
  const res = spawnSync(process.execPath, ['--check', file], {encoding: 'utf8'});
  if (res.status !== 0) {
    throw new Error(`${file}: syntax check failed: ${res.error?.message || res.stderr.trim()}`);
  }
}

async function verifyPlugins(pluginsDir) {
  const checkedPlugins = [];
  for (const name of [...REQUIRED_PLUGINS, 'dsh-watcher']) {
    const dir = path.join(pluginsDir, name);
    if (!fs.existsSync(dir)) {
      if (REQUIRED_PLUGINS.includes(name)) throw new Error(`Missing required plugin directory: ${dir}`);
      continue;
    }
    const pkgFile = path.join(dir, 'package.json');
    const pkg = JSON.parse(fs.readFileSync(pkgFile, 'utf8'));
    assert.equal(pkg.name, name, `${pkgFile}: package name mismatch`);
    for (const depField of ['dependencies', 'peerDependencies', 'optionalDependencies', 'devDependencies']) {
      const deps = pkg[depField] || {};
      for (const [dep, ver] of Object.entries(deps)) {
        if (REMOVED_LEGACY_PACKAGES.includes(dep)) {
          throw new Error(`${name}: forbidden legacy package ${dep} in ${depField}`);
        }
        if (String(ver).includes('0.2.2-rc.5')) {
          throw new Error(`${name}: stale 0.2.2-rc.5 pin for ${dep} in ${depField}`);
        }
      }
    }
    for (const jsFile of collectJsFiles(dir)) {
      checkSyntaxAndLf(jsFile);
      const src = fs.readFileSync(jsFile, 'utf8');
      if (src.includes('MessageSourceMap') && !src.includes('@deepseek-ai/dsh-llm/types')) {
        throw new Error(`${jsFile}: MessageSourceMap must be imported from @deepseek-ai/dsh-llm/types`);
      }
      if (src.includes('0.2.2-rc.5')) {
        throw new Error(`${jsFile}: stale 0.2.2-rc.5 reference found`);
      }
    }
    checkedPlugins.push(name);
  }

  // Export & contract checks on sm75-workbench
  const workbenchMod = await import(pathToFileURL(path.join(pluginsDir, 'sm75-workbench', 'lib', 'index.js')).href);
  assert.equal(typeof workbenchMod.apply, 'function', 'sm75-workbench must export apply()');
  assert.ok(Array.isArray(workbenchMod.inject), 'sm75-workbench must export inject[]');
  assert.equal(workbenchMod.resolveOwnsHost({role: 'user', ownsHost: true}, {}), false, 'user must never own host');
  assert.equal(workbenchMod.resolveOwnsHost({role: 'admin', ownsHost: true}, {}), true, 'admin may own host');
  assert.equal(workbenchMod.resolveOwnsHost({role: 'admin', ownsHost: false}, {}), false, 'ownsHost defaults false');
  const sanitized = workbenchMod.sanitizeProviderForDsh({
    models: [{id: 'test-model', input: ['text', 'image', 'video', 'audio']}],
  });
  assert.deepEqual(sanitized.models[0].input, ['text', 'image'], 'DSH provider input must strip video/audio');

  // Loopback URL validator & /sm75/model hot-swap checks (/v1 + /internal/dsh-v1, SSRF-safe)
  assert.equal(workbenchMod.normalizeLoopbackV1Url('http://127.0.0.1:8000'), 'http://127.0.0.1:8000/v1');
  assert.equal(workbenchMod.normalizeLoopbackV1Url('http://127.0.0.1:8000/v1/'), 'http://127.0.0.1:8000/v1');
  assert.equal(
    workbenchMod.normalizeLoopbackV1Url('http://127.0.0.1:1615/internal/dsh-v1'),
    'http://127.0.0.1:1615/internal/dsh-v1',
  );
  assert.equal(
    workbenchMod.normalizeLoopbackV1Url('http://127.0.0.1:1616/internal/dsh-v1/'),
    'http://127.0.0.1:1616/internal/dsh-v1',
  );
  assert.equal(workbenchMod.normalizeLoopbackV1Url('http://127.0.0.1:1616/internal/dsh-v1/v1'), null);
  assert.equal(workbenchMod.normalizeLoopbackV1Url('http://127.0.0.1:1616/other'), null);
  assert.equal(workbenchMod.normalizeLoopbackV1Url('http://198.51.100.1:1615/internal/dsh-v1'), null);
  assert.equal(workbenchMod.normalizeLoopbackV1Url('http://localhost:1615/internal/dsh-v1'), null);
  assert.equal(workbenchMod.normalizeLoopbackV1Url('https://127.0.0.1:1615/internal/dsh-v1'), null);

  const allowedUrls = new Set(['http://127.0.0.1:8000/v1', 'http://127.0.0.1:1615/internal/dsh-v1']);
  const hotSwappedInternal = workbenchMod.normalizeModelUpdatePayload(
    {
      provider: {
        apiKeyEnv: 'SM75_ENGINE_KEY',
        api: 'openai-completions',
        baseURL: 'http://127.0.0.1:1615/internal/dsh-v1/',
        models: [{id: 'Qwen4-35B-A3B-NVFP4', input: ['text', 'image']}],
      },
      defaultModel: {provider: 'sm75-local', model: 'Qwen4-35B-A3B-NVFP4'},
    },
    {},
    allowedUrls,
  );
  assert.equal(hotSwappedInternal.provider.baseURL, 'http://127.0.0.1:1615/internal/dsh-v1');
  const hotSwappedShort = workbenchMod.normalizeModelUpdatePayload(
    {model: 'Qwen4-35B-A3B-NVFP4', engineUrl: 'http://127.0.0.1:1615/internal/dsh-v1'},
    {provider: {baseURL: 'http://127.0.0.1:1615/internal/dsh-v1'}},
    allowedUrls,
  );
  assert.equal(hotSwappedShort.provider.baseURL, 'http://127.0.0.1:1615/internal/dsh-v1');
  assert.throws(() => workbenchMod.normalizeModelUpdatePayload(
    {model: 'Qwen4-35B-A3B-NVFP4', engineUrl: 'http://198.51.100.1:1615/internal/dsh-v1'},
    {},
    allowedUrls,
  ));
  assert.throws(() => workbenchMod.normalizeModelUpdatePayload(
    {model: 'Qwen4-35B-A3B-NVFP4', engineUrl: 'http://127.0.0.1:9999/internal/dsh-v1'},
    {},
    allowedUrls,
  ));

  // sm75-brand client contract checks (safe without compiled bundle scroll-handoff patch)
  const brandClient = fs.readFileSync(path.join(pluginsDir, 'sm75-brand', 'lib', 'client.js'), 'utf8');
  assert.match(brandClient, /\bid:\s*["']sm75-brand["']/, 'sm75-brand must register module id "sm75-brand"');
  assert.match(brandClient, /typeof\s+sm75CreateScrollHandoff\s*===\s*["']function["']/, 'sm75-brand must guard optional sm75CreateScrollHandoff');

  // sm75-workspace-tools source export check (imports DSH peer packages only inside DSH runtime)
  const wsToolsSrc = fs.readFileSync(path.join(pluginsDir, 'sm75-workspace-tools', 'lib', 'index.js'), 'utf8');
  assert.match(wsToolsSrc, /export\s+const\s+inject\s*=/, 'sm75-workspace-tools must export inject');
  assert.match(wsToolsSrc, /export\s+function\s+apply\s*\(/, 'sm75-workspace-tools must export apply');

  return checkedPlugins;
}

function verifyWorkerScriptsAndDryRun(dshBase) {
  for (const name of ['launch-worker.mjs', 'install-dsh-plugins.mjs', 'verify-dsh-040.mjs']) {
    const file = path.join(here, name);
    if (!fs.existsSync(file)) continue;
    checkSyntaxAndLf(file);
    const src = fs.readFileSync(file, 'utf8');
    if (name !== 'verify-dsh-040.mjs' && /\b[a-f0-9]{64}\b/i.test(src)) {
      throw new Error(`${name}: brittle 64-hex SHA-256 constant detected`);
    }
  }

  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'sm75-dsh040-dryrun-'));
  const sentinelSecret = 'dryrun-secret-key-9f3a';
  try {
    const homeDir = path.join(tmpRoot, 'home');
    const workspaceDir = path.join(tmpRoot, 'workspace');
    const proc = spawnSync(process.execPath, [path.join(here, 'launch-worker.mjs'), '--dry-run'], {
      encoding: 'utf8',
      env: {
        ...process.env,
        SM75_DSH_HOME: homeDir,
        SM75_DSH_WORKSPACE: workspaceDir,
        SM75_DSH_PORT: '3199',
        SM75_DSH_ROLE: 'user',
        SM75_DSH_ENGINE_URL: 'http://127.0.0.1:8000/v1',
        SM75_DSH_MODEL: 'Qwen4-35B-A3B-NVFP4',
        SM75_DSH_API_KEY: sentinelSecret,
        SM75_DSH_CONTEXT_LEN: '131072',
        SM75_DSH_ALLOW_IMAGE: '1',
        SM75_DSH_BASE: dshBase,
      },
    });
    assert.equal(proc.status, 0, `launch-worker.mjs --dry-run failed: ${proc.stderr}`);
    assert.ok(!proc.stdout.includes(sentinelSecret), 'dry-run stdout leaked API key');
    assert.ok(!proc.stderr.includes(sentinelSecret), 'dry-run stderr leaked API key');
    const summary = JSON.parse(proc.stdout);
    assert.equal(summary.dryRun, true);
    assert.equal(summary.role, 'user');
    assert.equal(summary.ownsHost, false);
    assert.deepEqual(summary.input, ['text', 'image']);

    const yamlText = fs.readFileSync(summary.settingsPath, 'utf8');
    assert.ok(!yamlText.includes('\r'), 'settings.yaml must be pure LF');
    assert.ok(!yamlText.includes(sentinelSecret), 'settings.yaml leaked API key');
    assert.ok(!yamlText.includes('"video"'), 'settings.yaml must never include video modality');
    assert.ok(yamlText.includes('apiKeyEnv: "SM75_ENGINE_KEY"'), 'settings.yaml must reference SM75_ENGINE_KEY');
    assert.ok(yamlText.includes(`documentsDirectory: ${JSON.stringify(path.resolve(workspaceDir))}`), 'settings.yaml documentsDirectory mismatch');
    assert.ok(yamlText.includes('session-search.sqlite'), 'settings.yaml missing session-search.sqlite path');

    const patch = JSON.parse(fs.readFileSync(summary.patchPath, 'utf8'));
    const insertRow = patch.find(item => Array.isArray(item.insert));
    assert.ok(insertRow, 'patch JSON missing insert array');
    const wb = insertRow.insert.find(item => item.id === 'sm75-workbench');
    assert.equal(wb?.config?.ownsHost, false, 'patch JSON must set ownsHost=false for user role');
    assert.equal(wb?.config?.role, 'user');
    assert.deepEqual(wb?.config?.provider?.models?.[0]?.input, ['text', 'image']);

    // Also verify loopback /internal/dsh-v1 proxy URL preservation and non-loopback rejection.
    const internalHome = path.join(tmpRoot, 'home-internal');
    const internalWorkspace = path.join(tmpRoot, 'workspace-internal');
    const internalProc = spawnSync(process.execPath, [path.join(here, 'launch-worker.mjs'), '--dry-run'], {
      encoding: 'utf8',
      env: {
        ...process.env,
        SM75_DSH_HOME: internalHome,
        SM75_DSH_WORKSPACE: internalWorkspace,
        SM75_DSH_PORT: '3200',
        SM75_DSH_ROLE: 'user',
        SM75_DSH_ENGINE_URL: 'http://127.0.0.1:1615/internal/dsh-v1/',
        SM75_DSH_MODEL: 'Qwen4-35B-A3B-NVFP4',
        SM75_DSH_API_KEY: sentinelSecret,
        SM75_DSH_BASE: dshBase,
      },
    });
    assert.equal(internalProc.status, 0, `launch-worker.mjs --dry-run (/internal/dsh-v1) failed: ${internalProc.stderr}`);
    const internalSummary = JSON.parse(internalProc.stdout);
    assert.equal(internalSummary.engineUrl, 'http://127.0.0.1:1615/internal/dsh-v1');
    const internalYaml = fs.readFileSync(internalSummary.settingsPath, 'utf8');
    assert.ok(internalYaml.includes('baseURL: "http://127.0.0.1:1615/internal/dsh-v1"'), 'settings.yaml must preserve /internal/dsh-v1');
    const internalPatch = JSON.parse(fs.readFileSync(internalSummary.patchPath, 'utf8'));
    const internalWb = internalPatch.find(item => Array.isArray(item.insert))?.insert.find(item => item.id === 'sm75-workbench');
    assert.equal(internalWb?.config?.provider?.baseURL, 'http://127.0.0.1:1615/internal/dsh-v1');

    const badHost = spawnSync(process.execPath, [path.join(here, 'launch-worker.mjs'), '--dry-run'], {
      encoding: 'utf8',
      env: {
        ...process.env,
        SM75_DSH_HOME: path.join(tmpRoot, 'home-bad'),
        SM75_DSH_WORKSPACE: path.join(tmpRoot, 'workspace-bad'),
        SM75_DSH_PORT: '3201',
        SM75_DSH_ENGINE_URL: 'http://198.51.100.1:1615/internal/dsh-v1',
        SM75_DSH_MODEL: 'Qwen4-35B-A3B-NVFP4',
      },
    });
    assert.notEqual(badHost.status, 0, 'non-loopback /internal/dsh-v1 host must be rejected');

    // Also verify disjoint home/workspace check fails closed.
    const badOverlap = spawnSync(process.execPath, [path.join(here, 'launch-worker.mjs'), '--dry-run'], {
      encoding: 'utf8',
      env: {
        ...process.env,
        SM75_DSH_HOME: homeDir,
        SM75_DSH_WORKSPACE: path.join(homeDir, 'sub'),
        SM75_DSH_PORT: '3199',
        SM75_DSH_ENGINE_URL: 'http://127.0.0.1:8000/v1',
        SM75_DSH_MODEL: 'Qwen4-35B-A3B-NVFP4',
      },
    });
    assert.notEqual(badOverlap.status, 0, 'overlapping home/workspace must be rejected');
    return {yamlBytes: yamlText.length, patchBytes: fs.statSync(summary.patchPath).size};
  } finally {
    fs.rmSync(tmpRoot, {recursive: true, force: true});
  }
}

async function verifyInstalledDsh(dshBase) {
  if (!nodeVersionSupported(process.version)) {
    throw new Error(`Node ${process.version} does not satisfy @deepseek-ai/dsh@${EXPECTED_DSH_VERSION} engine requirement (^24.22.3 || >=26.13.1)`);
  }
  const dshPkgPath = path.join(dshBase, '@deepseek-ai', 'dsh', 'package.json');
  const dshPkg = JSON.parse(fs.readFileSync(dshPkgPath, 'utf8'));
  assert.equal(dshPkg.version, EXPECTED_DSH_VERSION, `Expected DSH ${EXPECTED_DSH_VERSION}, got ${dshPkg.version}`);
  for (const removed of REMOVED_LEGACY_PACKAGES) {
    assert.ok(!dshPkg.dependencies?.[removed], `Removed legacy package still declared: ${removed}`);
  }
  const binJs = path.join(dshBase, '@deepseek-ai', 'dsh', 'lib', 'bin.js');
  assert.ok(fs.existsSync(binJs), `Missing DSH bin entrypoint: ${binJs}`);
  const binCheck = spawnSync(process.execPath, ['--check', binJs], {encoding: 'utf8'});
  assert.equal(binCheck.status, 0, `DSH lib/bin.js syntax check failed: ${binCheck.stderr}`);

  // Verify @deepseek-ai/dsh-llm resolves and loads cleanly under Node 24.
  const llmPkgPath = path.join(dshBase, '@deepseek-ai', 'dsh-llm', 'package.json');
  const llmPkg = JSON.parse(fs.readFileSync(llmPkgPath, 'utf8'));
  const llmEntry = path.join(dshBase, '@deepseek-ai', 'dsh-llm', llmPkg.main || 'lib/index.js');
  const llmMod = await import(pathToFileURL(llmEntry).href);
  assert.ok(llmMod && typeof llmMod === 'object', '@deepseek-ai/dsh-llm failed to load');

  const presentOptional = OPTIONAL_040_PACKAGES.filter(name =>
    fs.existsSync(path.join(dshBase, name, 'package.json')),
  );

  // If yaml is installed inside DSH node_modules, parse the generated settings.yaml strictly.
  const yamlPkg = path.join(dshBase, 'yaml', 'package.json');
  if (fs.existsSync(yamlPkg)) {
    const yamlMod = await import(pathToFileURL(path.join(dshBase, 'yaml', 'dist', 'index.js')).href).catch(() => null);
    if (yamlMod?.parse) {
      const workerMod = await import(pathToFileURL(path.join(here, 'launch-worker.mjs')).href);
      const sampleHome = path.join(os.tmpdir(), 'sm75-verify-home');
      const sampleWs = path.join(os.tmpdir(), 'sm75-verify-ws');
      const sampleCfg = workerMod.buildWorkerConfig({
        SM75_DSH_HOME: sampleHome,
        SM75_DSH_WORKSPACE: sampleWs,
        SM75_DSH_PORT: '3199',
        SM75_DSH_ROLE: 'user',
        SM75_DSH_ENGINE_URL: 'http://127.0.0.1:8000/v1',
        SM75_DSH_MODEL: 'Qwen4-35B-A3B-NVFP4',
        SM75_DSH_ALLOW_IMAGE: '1',
      });
      const parsed = yamlMod.parse(workerMod.renderSettingsYaml(sampleCfg));
      assert.equal(parsed['workspace-controller'].documentsDirectory, path.resolve(sampleWs));
      assert.deepEqual(parsed['llm-pi-ai'].providers['sm75-local'].models[0].input, ['text', 'image']);
    }
  }
  return {dshVersion: dshPkg.version, llmVersion: llmPkg.version, presentOptional};
}

async function main() {
  const args = process.argv.slice(2);
  const pluginsOnly = args.includes('--plugins-only');
  const positional = args.filter(a => !a.startsWith('--'));
  const dshBase = positional[0] ? path.resolve(positional[0]) : '/opt/harness/node_modules';
  const pluginsDir = positional[1]
    ? path.resolve(positional[1])
    : path.resolve(here, '../workbench/console/plugins');

  const checkedPlugins = await verifyPlugins(pluginsDir);
  const dryRun = verifyWorkerScriptsAndDryRun(dshBase);
  const dsh = pluginsOnly ? {skipped: true} : await verifyInstalledDsh(dshBase);
  console.log(JSON.stringify({ok: true, expectedDshVersion: EXPECTED_DSH_VERSION, checkedPlugins, dryRun, dsh}));
}

main().catch(err => {
  console.error(`[verify-dsh-040] FAIL: ${err?.stack || err}`);
  process.exit(1);
});
