// SPDX-License-Identifier: Apache-2.0
// Deterministic offline unit & contract tests for the per-user/workspace
// DSH 0.4.0-rc.2 worker launcher (`rt/ultra/dsh-worker/launch-worker.mjs`).
// Covers VLLM-SM75-RT v0.2.2-beta8 configuration, locale, thinking, and security invariants.
// Zero external npm dependencies: Node.js built-ins only. Pure LF (CR=0).

import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  HARNESS_VERSION,
  WELCOME_NOTICE_VERSION,
  DEFAULT_READY_TIMEOUT_MS,
  filterDshInputModalities,
  normalizeLoopbackEngineUrl,
  deriveThinkingConfig,
  buildWorkerConfig,
  mergeSettingsObjects,
  renderSettingsYaml,
  renderPatchJson,
  parseReadyToken,
  redactSecrets,
} from '../ultra/dsh-worker/launch-worker.mjs';

const THIS_FILE = fileURLToPath(import.meta.url);
const HERE = path.dirname(THIS_FILE);
const LAUNCHER_PATH = path.resolve(HERE, '..', 'ultra', 'dsh-worker', 'launch-worker.mjs');

function makeTempDirs(tag) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), `sm75-dsh-worker-${tag}-`));
  const homeDir = path.join(root, 'dsh-home');
  const workspaceDir = path.join(root, 'workspace');
  return { root, homeDir, workspaceDir };
}

function makeBaseEnv(overrides = {}) {
  const baseRoot = path.join(os.tmpdir(), 'sm75-dsh-worker-unit-base');
  return {
    SM75_DSH_HOME: path.join(baseRoot, 'home'),
    SM75_DSH_WORKSPACE: path.join(baseRoot, 'workspace'),
    SM75_DSH_PORT: '18421',
    SM75_DSH_ROLE: 'admin',
    SM75_DSH_ENGINE_URL: 'http://127.0.0.1:8000/v1',
    SM75_DSH_MODEL: 'Qwen4-32B-Instruct',
    SM75_DSH_ARCH: 'qwen4',
    SM75_DSH_CONTEXT_LEN: '32768',
    SM75_DSH_ALLOW_IMAGE: '0',
    ...overrides,
  };
}

describe('launch-worker.mjs: v0.2.2-beta5 patch & plugin invariants', () => {
  test('buildWorkerConfig disables ui-sidebar and ui-brand-official while preserving SM75 plugins', () => {
    const cfg = buildWorkerConfig(makeBaseEnv({ SM75_DSH_ROLE: 'admin' }));

    assert.equal(cfg.role, 'admin');
    assert.equal(cfg.ownsHost, true);
    assert.equal(HARNESS_VERSION, '0.4.0-rc.2');

    const disableEntries = cfg.patch.filter((entry) => entry && typeof entry.id === 'string' && entry.disabled === true);
    assert.deepEqual(
      disableEntries.find((e) => e.id === 'ui-sidebar'),
      { id: 'ui-sidebar', disabled: true },
      'patch must disable ui-sidebar',
    );
    assert.deepEqual(
      disableEntries.find((e) => e.id === 'ui-brand-official'),
      { id: 'ui-brand-official', disabled: true },
      'patch must disable ui-brand-official',
    );
    assert.deepEqual(
      disableEntries.find((e) => e.id === 'ui-plugin-manager'),
      { id: 'ui-plugin-manager', disabled: true },
      'patch must disable ui-plugin-manager unconditionally (managed by SM75 Console PluginsView)',
    );

    const insertEntry = cfg.patch.find((entry) => Array.isArray(entry?.insert));
    assert.ok(insertEntry, 'patch must include an insert block');
    const insertedIds = insertEntry.insert.map((item) => item.id);
    assert.deepEqual(insertedIds, [
      'sm75-workbench',
      'sm75-brand',
      'dsh-watcher',
      'sm75-workspace-tools',
    ]);

    const workbenchInsert = insertEntry.insert.find((item) => item.id === 'sm75-workbench');
    assert.equal(workbenchInsert.name, 'sm75-workbench');
    assert.equal(workbenchInsert.config.role, 'admin');
    assert.equal(workbenchInsert.config.ownsHost, true);

    const systemPromptEntry = cfg.patch.find((entry) => entry?.id === 'system-prompt');
    assert.ok(systemPromptEntry?.config?.personaPrefix?.includes('简体中文'));

    // renderPatchJson must round-trip cleanly and terminate with LF.
    const rawPatch = renderPatchJson(cfg);
    assert.ok(rawPatch.endsWith('\n'));
    assert.equal(rawPatch.includes('\r'), false);
    const parsedPatch = JSON.parse(rawPatch);
    assert.deepEqual(parsedPatch, cfg.patch);
  });

  test('non-admin role disables ui-plugin-manager in addition to ui-sidebar and ui-brand-official', () => {
    for (const rawRole of ['user', '', 'viewer', 'ADMIN_FAKE']) {
      const env = makeBaseEnv();
      if (rawRole === '') delete env.SM75_DSH_ROLE;
      else env.SM75_DSH_ROLE = rawRole;

      const cfg = buildWorkerConfig(env);
      assert.equal(cfg.role, 'user');
      assert.equal(cfg.ownsHost, false);
      assert.deepEqual(
        cfg.patch.find((e) => e.id === 'ui-sidebar'),
        { id: 'ui-sidebar', disabled: true },
      );
      assert.deepEqual(
        cfg.patch.find((e) => e.id === 'ui-brand-official'),
        { id: 'ui-brand-official', disabled: true },
      );
      assert.deepEqual(
        cfg.patch.find((e) => e.id === 'ui-plugin-manager'),
        { id: 'ui-plugin-manager', disabled: true },
      );

      const insertEntry = cfg.patch.find((entry) => Array.isArray(entry?.insert));
      const workbenchInsert = insertEntry.insert.find((item) => item.id === 'sm75-workbench');
      assert.equal(workbenchInsert.config.role, 'user');
      assert.equal(workbenchInsert.config.ownsHost, false);
    }
  });
});

describe('launch-worker.mjs: settings.yaml & Chinese locale invariants', () => {
  test('buildWorkerConfig writes locale.preference = "zh" and managed sections into settingsObj', () => {
    const cfg = buildWorkerConfig(makeBaseEnv());

    assert.deepEqual(cfg.settingsObj.locale, { preference: 'zh' });
    assert.deepEqual(cfg.settingsObj['ui-brand-official'], { disabled: true });
    assert.deepEqual(cfg.settingsObj['ui-settings-general'], {
      welcomeNoticeVersion: WELCOME_NOTICE_VERSION,
    });
    assert.deepEqual(cfg.settingsObj['workspace-controller'], {
      documentsDirectory: cfg.workspaceDir,
    });
    assert.deepEqual(cfg.settingsObj['session-query-sqlite'], {
      path: cfg.sessionSearchPath,
      openAt: 'first-search',
    });

    const rendered = renderSettingsYaml(cfg);
    assert.ok(rendered.endsWith('\n'));
    assert.equal(rendered.includes('\r'), false);
    assert.match(rendered, /^locale:\n  preference: "zh"/m);
    assert.match(rendered, /^ui-brand-official:\n  disabled: true/m);
  });

  test('mergeSettingsObjects preserves valid explicit "zh" and "en" locale preferences', () => {
    const managed = buildWorkerConfig(makeBaseEnv()).settingsObj;

    const mergedEn = mergeSettingsObjects(
      {
        locale: { preference: 'en', fallback: 'zh' },
        'mcp-manager': { servers: { docs: { transport: 'stdio', command: 'node', args: [] } } },
        'llm-pi-ai': {
          providers: {
            'custom-ext': { api: 'openai-completions', baseURL: 'https://example.invalid/v1', models: [] },
            'sm75-local': { api: 'openai-completions', baseURL: 'http://127.0.0.1:9999/v1', models: [] },
          },
        },
        'ui-settings-general': { welcomeNoticeVersion: '1999-01-01.0', fontSize: 15 },
      },
      managed,
    );

    assert.equal(mergedEn.locale.preference, 'en');
    assert.equal(mergedEn.locale.fallback, 'zh');
    assert.deepEqual(mergedEn['mcp-manager'], {
      servers: { docs: { transport: 'stdio', command: 'node', args: [] } },
    });
    assert.ok(mergedEn['llm-pi-ai'].providers['custom-ext'], 'must preserve custom user provider');
    assert.deepEqual(
      mergedEn['llm-pi-ai'].providers['sm75-local'],
      managed['llm-pi-ai'].providers['sm75-local'],
      'must overwrite sm75-local provider with managed config',
    );
    assert.equal(mergedEn['ui-settings-general'].welcomeNoticeVersion, WELCOME_NOTICE_VERSION);
    assert.equal(mergedEn['ui-settings-general'].fontSize, 15);

    const mergedZh = mergeSettingsObjects({ locale: { preference: ' zh ' } }, managed);
    assert.equal(mergedZh.locale.preference, 'zh');

    const mergedEnPadded = mergeSettingsObjects({ locale: { preference: ' en ' } }, managed);
    assert.equal(mergedEnPadded.locale.preference, 'en');
  });

  test('mergeSettingsObjects defaults missing, empty, or invalid locale.preference to "zh"', () => {
    const managed = buildWorkerConfig(makeBaseEnv()).settingsObj;
    const invalidCases = [
      {},
      { locale: null },
      { locale: {} },
      { locale: { preference: '' } },
      { locale: { preference: '   ' } },
      { locale: { preference: null } },
      { locale: { preference: 123 } },
      { locale: { preference: true } },
      { locale: { preference: 'zh-CN' } },
      { locale: { preference: 'fr' } },
      { locale: { preference: 'auto' } },
    ];

    for (const existing of invalidCases) {
      const merged = mergeSettingsObjects(existing, managed);
      assert.equal(
        merged.locale.preference,
        'zh',
        `expected default "zh" for existing=${JSON.stringify(existing)}`,
      );
    }

    // Prototype pollution keys must be ignored safely.
    const malicious = JSON.parse('{"__proto__":{"polluted":true},"locale":{"preference":"bad"}}');
    const safeMerged = mergeSettingsObjects(malicious, managed);
    assert.equal(safeMerged.locale.preference, 'zh');
    assert.equal(({}).polluted, undefined);
  });
});

describe('launch-worker.mjs: thinking configuration invariants', () => {
  test('Qwen4 uses default "high" with off/low/high/xhigh and chat-template kwargs', () => {
    const viaModel = deriveThinkingConfig('Qwen4-32B-Instruct', '');
    const viaArch = deriveThinkingConfig('local-model', 'qwen4');

    for (const cfg of [viaModel, viaArch]) {
      assert.equal(cfg.reasoning, 'high');
      assert.deepEqual(cfg.modelExtra.reasoningEfforts, {
        off: null,
        low: 'low',
        high: 'high',
        xhigh: 'xhigh',
      });
      assert.equal('medium' in cfg.modelExtra.reasoningEfforts, false);
      assert.deepEqual(cfg.modelExtra.compat, {
        thinkingFormat: 'chat-template',
        chatTemplateKwargs: {
          enable_thinking: { $var: 'thinking.enabled' },
          reasoning_effort: { $var: 'thinking.effort', omitWhenOff: true },
        },
      });
    }

    const workerCfg = buildWorkerConfig(makeBaseEnv({ SM75_DSH_MODEL: 'Qwen4-32B', SM75_DSH_ARCH: '' }));
    assert.equal(workerCfg.provider.reasoning, 'high');
    assert.equal(workerCfg.defaultModel.reasoningEffort, 'high');
    const modelObj = workerCfg.provider.models[0];
    assert.equal(modelObj.id, 'Qwen4-32B');
    assert.equal(modelObj.name, 'Qwen4-32B');
    assert.equal('reasoning' in modelObj, false, 'model must not carry obsolete reasoning flag');
    assert.equal('defaultReasoningEffort' in modelObj, false, 'model must not carry obsolete defaultReasoningEffort');
    assert.deepEqual(modelObj.reasoningEfforts, { off: null, low: 'low', high: 'high', xhigh: 'xhigh' });
  });

  test('buildWorkerConfig sets provider.models[0].name === model alongside id === model (beta6)', () => {
    for (const model of ['Qwen4-35B-A3B-NVFP4', 'Qwen3.8-27B-NVFP4', 'Muse-Glimmer-1.5-30B-NVFP4']) {
      const cfg = buildWorkerConfig(makeBaseEnv({ SM75_DSH_MODEL: model }));
      const modelObj = cfg.provider.models[0];
      assert.equal(modelObj.id, model);
      assert.equal(modelObj.name, model);
      assert.notEqual(modelObj.name, 'sm75-local');
      assert.equal(cfg.defaultModel.model, model);

      const settingsModel = cfg.settingsObj['llm-pi-ai'].providers['sm75-local'].models[0];
      assert.equal(settingsModel.id, model);
      assert.equal(settingsModel.name, model);

      const yaml = renderSettingsYaml(cfg);
      assert.ok(yaml.includes(`id: ${JSON.stringify(model)}`), `settings.yaml must emit id for ${model}`);
      assert.ok(yaml.includes(`name: ${JSON.stringify(model)}`), `settings.yaml must emit name for ${model}`);
    }
  });

  test('Muse / Glimmer uses default "xhigh" with off/low/medium/high/xhigh and chat-template kwargs', () => {
    const viaMuse = deriveThinkingConfig('Muse-27B', '');
    const viaGlimmer = deriveThinkingConfig('Glimmer-8B', '');
    const viaArch = deriveThinkingConfig('custom-ckpt', 'muse_v2');

    for (const cfg of [viaMuse, viaGlimmer, viaArch]) {
      assert.equal(cfg.reasoning, 'xhigh');
      assert.deepEqual(cfg.modelExtra.reasoningEfforts, {
        off: null,
        low: 'low',
        medium: 'medium',
        high: 'high',
        xhigh: 'xhigh',
      });
      assert.equal(cfg.modelExtra.compat.thinkingFormat, 'chat-template');
      assert.deepEqual(cfg.modelExtra.compat.chatTemplateKwargs, {
        enable_thinking: { $var: 'thinking.enabled' },
        reasoning_effort: { $var: 'thinking.effort', omitWhenOff: true },
      });
    }

    const workerCfg = buildWorkerConfig(makeBaseEnv({ SM75_DSH_MODEL: 'Muse-Ultra', SM75_DSH_ARCH: '' }));
    assert.equal(workerCfg.provider.reasoning, 'xhigh');
    assert.equal(workerCfg.defaultModel.reasoningEffort, 'xhigh');
    const modelObj = workerCfg.provider.models[0];
    assert.equal('reasoning' in modelObj, false);
    assert.equal('defaultReasoningEffort' in modelObj, false);
    assert.deepEqual(modelObj.reasoningEfforts, {
      off: null,
      low: 'low',
      medium: 'medium',
      high: 'high',
      xhigh: 'xhigh',
    });
  });

  test('Qwen3.8 uses default "high" with off/low/medium/high and qwen-chat-template compat', () => {
    const cfg = deriveThinkingConfig('Qwen3.8-14B-Instruct', '');
    assert.equal(cfg.reasoning, 'high');
    assert.deepEqual(cfg.modelExtra.reasoningEfforts, {
      off: null,
      low: 'low',
      medium: 'medium',
      high: 'high',
    });
    assert.equal('xhigh' in cfg.modelExtra.reasoningEfforts, false);
    assert.deepEqual(cfg.modelExtra.compat, {
      thinkingFormat: 'qwen-chat-template',
      thinkingTokenBudgetField: 'thinking_token_budget',
    });

    const workerCfg = buildWorkerConfig(makeBaseEnv({ SM75_DSH_MODEL: 'Qwen3.8-14B', SM75_DSH_ARCH: '' }));
    assert.equal(workerCfg.provider.reasoning, 'high');
    assert.equal(workerCfg.defaultModel.reasoningEffort, 'high');
    assert.deepEqual(workerCfg.provider.thinkingBudgets, { low: 1024, medium: 4096, high: 16384 });
    const modelObj = workerCfg.provider.models[0];
    assert.equal('reasoning' in modelObj, false);
    assert.equal('defaultReasoningEffort' in modelObj, false);
    assert.deepEqual(modelObj.compat, {
      thinkingFormat: 'qwen-chat-template',
      thinkingTokenBudgetField: 'thinking_token_budget',
    });
  });
});

describe('launch-worker.mjs: security & validation invariants', () => {
  test('enforces strictly disjoint absolute homeDir and workspaceDir', () => {
    const baseRoot = path.join(os.tmpdir(), 'sm75-disjoint-check');
    const dirA = path.join(baseRoot, 'alpha');

    // Identical paths rejected
    assert.throws(
      () => buildWorkerConfig(makeBaseEnv({ SM75_DSH_HOME: dirA, SM75_DSH_WORKSPACE: dirA })),
      /strictly disjoint/i,
    );
    // Workspace inside home rejected
    assert.throws(
      () => buildWorkerConfig(makeBaseEnv({
        SM75_DSH_HOME: dirA,
        SM75_DSH_WORKSPACE: path.join(dirA, 'nested-ws'),
      })),
      /strictly disjoint/i,
    );
    // Home inside workspace rejected
    assert.throws(
      () => buildWorkerConfig(makeBaseEnv({
        SM75_DSH_HOME: path.join(dirA, 'nested-home'),
        SM75_DSH_WORKSPACE: dirA,
      })),
      /strictly disjoint/i,
    );
    // Relative path rejected
    assert.throws(
      () => buildWorkerConfig(makeBaseEnv({ SM75_DSH_HOME: 'relative/home' })),
      /absolute path/i,
    );
    // Control chars rejected
    assert.throws(
      () => buildWorkerConfig(makeBaseEnv({ SM75_DSH_WORKSPACE: `${dirA}\nfoo` })),
      /invalid control characters/i,
    );
    // Prefix-similar sibling directories are allowed (disjoint)
    const siblingCfg = buildWorkerConfig(makeBaseEnv({
      SM75_DSH_HOME: path.join(baseRoot, 'user1'),
      SM75_DSH_WORKSPACE: path.join(baseRoot, 'user1-workspace'),
    }));
    assert.notEqual(siblingCfg.homeDir, siblingCfg.workspaceDir);
  });

  test('normalizeLoopbackEngineUrl restricts strictly to http://127.0.0.1:<port>/v1 or /internal/dsh-v1', () => {
    assert.equal(normalizeLoopbackEngineUrl('http://127.0.0.1:8000'), 'http://127.0.0.1:8000/v1');
    assert.equal(normalizeLoopbackEngineUrl('http://127.0.0.1:8000/'), 'http://127.0.0.1:8000/v1');
    assert.equal(normalizeLoopbackEngineUrl('http://127.0.0.1:8000/v1'), 'http://127.0.0.1:8000/v1');
    assert.equal(normalizeLoopbackEngineUrl('http://127.0.0.1:1616/v1/'), 'http://127.0.0.1:1616/v1');
    assert.equal(normalizeLoopbackEngineUrl('http://127.0.0.1:1615/internal/dsh-v1'), 'http://127.0.0.1:1615/internal/dsh-v1');
    assert.equal(normalizeLoopbackEngineUrl('http://127.0.0.1:1615/internal/dsh-v1/'), 'http://127.0.0.1:1615/internal/dsh-v1');
    assert.equal(normalizeLoopbackEngineUrl('http://127.0.0.1'), 'http://127.0.0.1:80/v1');

    const badUrls = [
      '',
      'not-a-url',
      'https://127.0.0.1:8000/v1',
      'https://127.0.0.1:1615/internal/dsh-v1',
      'http://localhost:8000/v1',
      'http://localhost:1615/internal/dsh-v1',
      'http://0.0.0.0:8000/v1',
      'http://0.0.0.0:1615/internal/dsh-v1',
      'http://192.0.2.10:8000/v1',
      'http://192.0.2.10:1615/internal/dsh-v1',
      'http://example.invalid:8000/v1',
      'http://example.invalid:1615/internal/dsh-v1',
      'http://user:pass@127.0.0.1:8000/v1',
      'http://127.0.0.1:8000/v1?token=abc',
      'http://127.0.0.1:1615/internal/dsh-v1?token=abc',
      'http://127.0.0.1:8000/v1#frag',
      'http://127.0.0.1:8000/v2',
      'http://127.0.0.1:8000/v1/chat/completions',
      'http://127.0.0.1:1615/internal/dsh-v2',
      'http://127.0.0.1:0/v1',
    ];
    for (const url of badUrls) {
      assert.throws(() => normalizeLoopbackEngineUrl(url), `expected rejection for ${JSON.stringify(url)}`);
    }

    const proxyCfg = buildWorkerConfig(
      makeBaseEnv({ SM75_DSH_ENGINE_URL: 'http://127.0.0.1:1615/internal/dsh-v1' }),
    );
    assert.equal(proxyCfg.engineUrl, 'http://127.0.0.1:1615/internal/dsh-v1');
    assert.equal(proxyCfg.provider.baseURL, 'http://127.0.0.1:1615/internal/dsh-v1');
    assert.throws(
      () => buildWorkerConfig(makeBaseEnv({ SM75_DSH_ENGINE_URL: 'http://192.0.2.10:1615/internal/dsh-v1' })),
      /127\.0\.0\.1/,
    );
  });

  test('filterDshInputModalities allows only "text" and "image" modalities', () => {
    assert.deepEqual(filterDshInputModalities(null, false), ['text']);
    assert.deepEqual(filterDshInputModalities(null, true), ['text', 'image']);
    assert.deepEqual(
      filterDshInputModalities(['text', 'video', 'audio', 'image', 'text', 'pdf']),
      ['text', 'image'],
    );
    assert.deepEqual(filterDshInputModalities(['video', 'audio']), ['text']);
    assert.deepEqual(filterDshInputModalities([]), ['text']);

    const textOnlyCfg = buildWorkerConfig(makeBaseEnv({ SM75_DSH_ALLOW_IMAGE: 'false' }));
    assert.deepEqual(textOnlyCfg.input, ['text']);
    assert.deepEqual(textOnlyCfg.provider.models[0].input, ['text']);

    const visionCfg = buildWorkerConfig(makeBaseEnv({ SM75_DSH_ALLOW_IMAGE: 'true' }));
    assert.deepEqual(visionCfg.input, ['text', 'image']);
    assert.deepEqual(visionCfg.provider.models[0].input, ['text', 'image']);
  });

  test('validates port, model, contextWindow, publicBase, and readyTimeoutMs', () => {
    assert.throws(() => buildWorkerConfig(makeBaseEnv({ SM75_DSH_PORT: '0' })), /SM75_DSH_PORT/);
    assert.throws(() => buildWorkerConfig(makeBaseEnv({ SM75_DSH_PORT: '65536' })), /SM75_DSH_PORT/);
    assert.throws(() => buildWorkerConfig(makeBaseEnv({ SM75_DSH_MODEL: '' })), /SM75_DSH_MODEL/);
    assert.throws(() => buildWorkerConfig(makeBaseEnv({ SM75_DSH_MODEL: 'bad\nmodel' })), /SM75_DSH_MODEL/);
    assert.throws(() => buildWorkerConfig(makeBaseEnv({ SM75_DSH_CONTEXT_LEN: '-1' })), /SM75_DSH_CONTEXT_LEN/);
    assert.throws(() => buildWorkerConfig(makeBaseEnv({ SM75_DSH_PUBLIC_BASE: '//evil.invalid' })), /SM75_DSH_PUBLIC_BASE/);
    assert.throws(() => buildWorkerConfig(makeBaseEnv({ SM75_DSH_PUBLIC_BASE: '/dsh/../admin' })), /SM75_DSH_PUBLIC_BASE/);

    const okCfg = buildWorkerConfig(makeBaseEnv({
      SM75_DSH_PUBLIC_BASE: '/dsh/w/main/',
      SM75_DSH_READY_TIMEOUT_MS: '500',
    }));
    assert.equal(okCfg.publicBase, '/dsh/w/main');
    assert.equal(okCfg.readyTimeoutMs, DEFAULT_READY_TIMEOUT_MS);
  });

  test('redacts tokens and secrets and never leaks API/control keys into settings or patch', () => {
    const apiSecret = 'sk-sm75-super-secret-engine-key-9999';
    const ctrlSecret = 'ctrl-sm75-super-secret-bearer-8888';

    assert.equal(
      parseReadyToken('Listening at http://127.0.0.1:18421/?token=first_tok then ?token=final-Tok_123'),
      'final-Tok_123',
    );
    assert.equal(parseReadyToken('no token present'), null);
    assert.equal(parseReadyToken(''), null);

    const rawLog = `GET http://127.0.0.1:18421/?foo=1&token=tok_abc123 key=${apiSecret} ctrl=${ctrlSecret}`;
    const redacted = redactSecrets(rawLog, [apiSecret, ctrlSecret, 'ab']);
    assert.equal(redacted.includes('tok_abc123'), false);
    assert.equal(redacted.includes(apiSecret), false);
    assert.equal(redacted.includes(ctrlSecret), false);
    assert.ok(redacted.includes('&token=[REDACTED]'));
    assert.ok(redacted.includes('key=[REDACTED]'));
    assert.ok(redacted.includes('ctrl=[REDACTED]'));

    const cfg = buildWorkerConfig(makeBaseEnv({
      SM75_DSH_API_KEY: apiSecret,
      SM75_WORKBENCH_CONTROL_KEY: ctrlSecret,
    }));
    const yamlText = renderSettingsYaml(cfg);
    const patchText = renderPatchJson(cfg);
    assert.equal(yamlText.includes(apiSecret), false);
    assert.equal(yamlText.includes(ctrlSecret), false);
    assert.equal(patchText.includes(apiSecret), false);
    assert.equal(patchText.includes(ctrlSecret), false);
  });

  test('--dry-run writes settings.yaml and sm75-plugins.patch.json atomically without leaking secrets', () => {
    const { root, homeDir, workspaceDir } = makeTempDirs('dryrun');
    const apiSecret = 'sk-sm75-dryrun-secret-4242';
    const ctrlSecret = 'ctrl-sm75-dryrun-secret-7373';
    try {
      const stdout = execFileSync(process.execPath, [LAUNCHER_PATH, '--dry-run'], {
        env: {
          PATH: process.env.PATH || '',
          SM75_DSH_HOME: homeDir,
          SM75_DSH_WORKSPACE: workspaceDir,
          SM75_DSH_PORT: '18429',
          SM75_DSH_ROLE: 'admin',
          SM75_DSH_ENGINE_URL: 'http://127.0.0.1:8000/v1',
          SM75_DSH_MODEL: 'Muse-27B',
          SM75_DSH_API_KEY: apiSecret,
          SM75_WORKBENCH_CONTROL_KEY: ctrlSecret,
        },
        encoding: 'utf8',
      });
      const summary = JSON.parse(stdout.trim());
      assert.equal(summary.dryRun, true);
      assert.equal(summary.harnessVersion, HARNESS_VERSION);
      assert.equal(summary.role, 'admin');
      assert.equal(summary.ownsHost, true);

      const settingsContent = fs.readFileSync(summary.settingsPath, 'utf8');
      const patchContent = fs.readFileSync(summary.patchPath, 'utf8');
      assert.match(settingsContent, /^locale:\n  preference: "zh"/m);
      assert.ok(settingsContent.includes('id: "Muse-27B"'));
      assert.ok(settingsContent.includes('name: "Muse-27B"'));
      assert.equal(settingsContent.includes(apiSecret), false);
      assert.equal(settingsContent.includes(ctrlSecret), false);
      assert.equal(patchContent.includes(apiSecret), false);
      assert.equal(patchContent.includes(ctrlSecret), false);

      const patchJson = JSON.parse(patchContent);
      assert.deepEqual(patchJson.find((e) => e.id === 'ui-sidebar'), { id: 'ui-sidebar', disabled: true });
      assert.deepEqual(patchJson.find((e) => e.id === 'ui-brand-official'), { id: 'ui-brand-official', disabled: true });
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });
});
