// SPDX-License-Identifier: Apache-2.0
// Deterministic offline unit & contract tests for:
//   - `rt/ultra/workbench/console/plugins/sm75-workbench/lib/index.js`
//   - `rt/ultra/workbench/console/plugins/sm75-brand/lib/client.js`
// Covers VLLM-SM75-RT v0.2.2-beta5 plugins API, sessions CRUD, and embedded bridge contracts.
// Zero external npm dependencies: Node.js built-ins only. Pure LF (CR=0).

import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { Readable } from 'node:stream';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

import {
  apply as applyWorkbenchPlugin,
  isInternalCordisPluginId,
  listPluginsSafe,
  listSessionsSafe,
  normalizeModelUpdatePayload,
  sanitizeProviderForDsh,
} from '../ultra/workbench/console/plugins/sm75-workbench/lib/index.js';

const THIS_FILE = fileURLToPath(import.meta.url);
const HERE = path.dirname(THIS_FILE);
const BRAND_CLIENT_PATH = path.resolve(
  HERE,
  '..',
  'ultra',
  'workbench',
  'console',
  'plugins',
  'sm75-brand',
  'lib',
  'client.js',
);

const TEST_CONTROL_KEY = 'sm75-unit-test-control-key-0123456789';

function createDefaultConfig(overrides = {}) {
  return {
    role: 'admin',
    ownsHost: true,
    provider: {
      apiKeyEnv: 'SM75_ENGINE_KEY',
      api: 'openai-completions',
      reasoning: 'high',
      baseURL: 'http://127.0.0.1:8000/v1',
      models: [{ id: 'Qwen4-32B', input: ['text'] }],
    },
    defaultModel: {
      provider: 'sm75-local',
      model: 'Qwen4-32B',
      reasoningEffort: 'high',
    },
    ...overrides,
  };
}

async function createWorkbenchHarness({
  config = {},
  services = {},
  settingsSections = [],
  waterfall = null,
  controlKey = TEST_CONTROL_KEY,
} = {}) {
  const prevControlKey = process.env.SM75_WORKBENCH_CONTROL_KEY;
  const prevRole = process.env.SM75_DSH_ROLE;
  if (controlKey === null) delete process.env.SM75_WORKBENCH_CONTROL_KEY;
  else process.env.SM75_WORKBENCH_CONTROL_KEY = controlKey;
  delete process.env.SM75_DSH_ROLE;

  const exactRoutes = new Map();
  const prefixRoutes = [];
  const mutateCalls = [];
  const replaceCalls = [];
  const describeCalls = [];
  const logErrors = [];

  const sectionMap = new Map(settingsSections.map((row) => [row.ns, row.value]));

  const ctx = {
    loader: {
      async await() {},
    },
    settings: {
      describe() {
        describeCalls.push(Date.now());
        return [...sectionMap.entries()].map(([ns, value]) => ({ ns, value }));
      },
      async mutate(ns, ops) {
        mutateCalls.push({ ns, ops });
      },
      async replace(ns, value) {
        replaceCalls.push({ ns, value });
        sectionMap.set(ns, value);
      },
    },
    webServer: {
      register(route) {
        if (route.kind === 'prefix') {
          prefixRoutes.push(route);
          prefixRoutes.sort((a, b) => b.path.length - a.path.length);
        } else {
          exactRoutes.set(route.path, route);
        }
      },
    },
    logger: {
      error(msg) {
        logErrors.push(String(msg));
      },
      warn() {},
      info() {},
    },
    get(name) {
      return Object.prototype.hasOwnProperty.call(services, name) ? services[name] : null;
    },
    async waterfall(event, payload, fallback) {
      if (typeof waterfall === 'function') {
        return waterfall(event, payload, fallback);
      }
      return typeof fallback === 'function' ? fallback() : [];
    },
  };

  applyWorkbenchPlugin(ctx, createDefaultConfig(config));
  // Flush microtasks so settle() finishes cleanly before test requests run.
  for (let i = 0; i < 6; i++) {
    await Promise.resolve();
  }

  async function request(method, rawUrl, { body, headers = {}, auth = true } = {}) {
    const pathOnly = rawUrl.split(/[?#]/, 1)[0];
    let route = exactRoutes.get(pathOnly);
    if (!route) {
      route = prefixRoutes.find((r) => pathOnly.startsWith(r.path));
    }
    assert.ok(route, `No route registered for ${method} ${rawUrl}`);

    const payload = body === undefined
      ? ''
      : (typeof body === 'string' ? body : JSON.stringify(body));
    const req = Readable.from(payload ? [Buffer.from(payload, 'utf8')] : []);
    req.method = method;
    req.url = rawUrl;
    req.headers = { ...headers };
    if (auth && controlKey !== null && !('authorization' in req.headers)) {
      req.headers.authorization = `Bearer ${controlKey}`;
    }

    let status = 200;
    let resHeaders = {};
    let resBody = '';
    let ended = false;
    const res = {
      writeHead(code, hdrs = {}) {
        status = code;
        resHeaders = hdrs;
      },
      end(chunk = '') {
        resBody += chunk ? String(chunk) : '';
        ended = true;
      },
    };

    await route.handler(req, res);
    assert.equal(ended, true, `Handler for ${method} ${rawUrl} must call res.end()`);
    let json = null;
    try {
      json = resBody ? JSON.parse(resBody) : null;
    } catch {
      json = null;
    }
    return { status, headers: resHeaders, text: resBody, json };
  }

  function resetSpies() {
    mutateCalls.length = 0;
    replaceCalls.length = 0;
    describeCalls.length = 0;
    logErrors.length = 0;
  }

  function cleanup() {
    if (prevControlKey === undefined) delete process.env.SM75_WORKBENCH_CONTROL_KEY;
    else process.env.SM75_WORKBENCH_CONTROL_KEY = prevControlKey;
    if (prevRole === undefined) delete process.env.SM75_DSH_ROLE;
    else process.env.SM75_DSH_ROLE = prevRole;
  }

  return {
    ctx,
    request,
    mutateCalls,
    replaceCalls,
    describeCalls,
    logErrors,
    resetSpies,
    cleanup,
  };
}

// =============================================================================
// 1. listPluginsSafe(ctx) & isInternalCordisPluginId()
// =============================================================================
describe('sm75-workbench: listPluginsSafe(ctx)', () => {
  test('maps pluginManager.listBundles() with localized Chinese metadata and normalized fields', async () => {
    let listBundlesCalled = 0;
    let describeCalled = 0;

    const ctx = {
      get(name) {
        if (name !== 'pluginManager') return null;
        return {
          async listBundles() {
            listBundlesCalled++;
            return [
              {
                id: '@deepseek-ai/dsh-browser-bundle',
                displayName: 'Browser Automation',
                description: 'Control headless browsers',
                version: '1.2.3',
                enabled: true,
                installed: true,
                official: true,
              },
              {
                packageName: '@deepseek-ai/dsh-git-bundle',
                i18n: {
                  zh: {
                    name: 'Git 自定义中文名',
                    description: '来自上游 i18n 的中文描述',
                  },
                },
                version: '0.9.0',
                selected: false,
                installed: true,
                readOnlyReason: 'Workspace core bundle',
                source: 'official',
                category: 'dev',
              },
              {
                id: '@community/custom-search',
                localizedName: { zh: '社区检索引擎', en: 'Community Search' },
                localizedDesc: { zh: '提供自定义向量检索能力' },
                version: '2.0.1',
                disabled: false,
                installed: false,
                source: 'marketplace',
                category: 'search',
              },
              {
                id: 'dsh-web-search-bundle',
                name: 'dsh-web-search-bundle',
                version: '1.0.0',
                enabled: true,
              },
            ];
          },
        };
      },
      settings: {
        describe() {
          describeCalled++;
          return [{ ns: 'llm-pi-ai', value: {} }];
        },
      },
    };

    const plugins = await listPluginsSafe(ctx);
    assert.equal(listBundlesCalled, 1);
    assert.equal(describeCalled, 0, 'listPluginsSafe must never touch ctx.settings.describe()');
    assert.equal(plugins.length, 4);

    assert.deepEqual(plugins[0], {
      id: '@deepseek-ai/dsh-browser-bundle',
      name: '浏览器自动化',
      description: '提供网页浏览、页面交互与截图采集能力',
      version: '1.2.3',
      enabled: true,
      installed: true,
      protected: false,
      source: 'official',
      category: 'bundle',
    });

    assert.deepEqual(plugins[1], {
      id: '@deepseek-ai/dsh-git-bundle',
      name: 'Git 自定义中文名',
      description: '来自上游 i18n 的中文描述',
      version: '0.9.0',
      enabled: false,
      installed: true,
      protected: true,
      source: 'official',
      category: 'dev',
    });

    assert.deepEqual(plugins[2], {
      id: '@community/custom-search',
      name: '社区检索引擎',
      description: '提供自定义向量检索能力',
      version: '2.0.1',
      enabled: true,
      installed: false,
      protected: false,
      source: 'marketplace',
      category: 'search',
    });

    assert.deepEqual(plugins[3], {
      id: 'dsh-web-search-bundle',
      name: '联网搜索',
      description: '提供实时网页检索与内容抓取能力',
      version: '1.0.0',
      enabled: true,
      installed: true,
      protected: false,
      source: 'installed',
      category: 'bundle',
    });
  });

  test('never falls back to ctx.settings.describe() or leaks internal Cordis namespaces when pluginManager is absent or empty', async () => {
    const internalSettings = [
      { ns: 'llm-pi-ai', value: {} },
      { ns: 'agent-default-model', value: {} },
      { ns: 'session-log-deepseek', value: {} },
      { ns: 'auxiliary-model-foo', value: {} },
      { ns: 'ui-settings-general', value: {} },
      { ns: 'sm75-workbench', value: {} },
    ];
    let describeCalls = 0;
    const settings = {
      describe() {
        describeCalls++;
        return internalSettings;
      },
    };

    // Case 1: pluginManager absent
    const resAbsent = await listPluginsSafe({ get: () => null, settings });
    assert.deepEqual(resAbsent, []);
    assert.equal(describeCalls, 0);

    // Case 2: listBundles returns empty array
    const resEmptyArr = await listPluginsSafe({
      get: (k) => (k === 'pluginManager' ? { listBundles: async () => [] } : null),
      settings,
    });
    assert.deepEqual(resEmptyArr, []);
    assert.equal(describeCalls, 0);

    // Case 3: listBundles returns { bundles: [] }
    const resEmptyObj = await listPluginsSafe({
      get: (k) => (k === 'pluginManager' ? { listBundles: async () => ({ bundles: [] }) } : null),
      settings,
    });
    assert.deepEqual(resEmptyObj, []);
    assert.equal(describeCalls, 0);

    // Case 4: listBundles throws
    const resThrow = await listPluginsSafe({
      get: (k) => (k === 'pluginManager' ? { listBundles: async () => { throw new Error('boom'); } } : null),
      settings,
    });
    assert.deepEqual(resThrow, []);
    assert.equal(describeCalls, 0);
  });

  test('fallback listPlugins() strictly filters internal Cordis namespaces via isInternalCordisPluginId()', async () => {
    const leakedCandidates = [
      'llm-pi-ai',
      'agent-default-model',
      'session-log-deepseek',
      'auxiliary-model-foo',
      'ui-settings-general',
      'sm75-workbench',
      'sm75-brand',
      'workspace-controller',
      'system-prompt',
      '@deepseek-ai/dsh-core-runtime',
      '@deepseek-ai/ui-sidebar',
      'mcp-manager',
      'locale',
    ];
    for (const internalId of leakedCandidates) {
      assert.equal(
        isInternalCordisPluginId(internalId),
        true,
        `expected isInternalCordisPluginId(${JSON.stringify(internalId)}) === true`,
      );
    }
    assert.equal(isInternalCordisPluginId(''), true);
    assert.equal(isInternalCordisPluginId(null), true);

    const allowedExternal = [
      '@deepseek-ai/dsh-browser-bundle',
      '@deepseek-ai/dsh-office-bundle',
      '@vendor/custom-analyzer',
      'dsh-memory-bundle',
    ];
    for (const extId of allowedExternal) {
      assert.equal(
        isInternalCordisPluginId(extId),
        false,
        `expected isInternalCordisPluginId(${JSON.stringify(extId)}) === false`,
      );
    }

    const ctx = {
      get(name) {
        if (name !== 'pluginManager') return null;
        return {
          async listPlugins() {
            return {
              plugins: [
                ...leakedCandidates.map((id) => ({ id, enabled: true })),
                { id: '@deepseek-ai/dsh-office-bundle', version: '1.1.0', enabled: true },
                { id: '@vendor/custom-analyzer', displayName: 'Custom Analyzer', version: '0.4.2', enabled: false },
              ],
            };
          },
        };
      },
    };

    const result = await listPluginsSafe(ctx);
    assert.deepEqual(
      result.map((p) => p.id),
      ['@deepseek-ai/dsh-office-bundle', '@vendor/custom-analyzer'],
    );
    assert.equal(result[0].name, '办公文档套件');
    assert.equal(result[1].name, 'Custom Analyzer');
  });
});

// =============================================================================
// 2. POST /sm75/plugins/toggle & GET /sm75/plugins
// =============================================================================
describe('sm75-workbench: POST /sm75/plugins/toggle', () => {
  test('calls pluginManager.setBundleEnabled(id, enabled) for valid non-protected bundle without touching settings.mutate', async () => {
    const toggleCalls = [];
    const bundles = [
      { id: '@deepseek-ai/dsh-browser-bundle', version: '1.0.0', enabled: true },
      { id: '@deepseek-ai/dsh-office-bundle', version: '1.0.0', enabled: true, protected: true },
    ];
    const h = await createWorkbenchHarness({
      config: { role: 'admin', ownsHost: true },
      services: {
        pluginManager: {
          async listBundles() {
            return bundles;
          },
          async setBundleEnabled(id, enabled) {
            toggleCalls.push({ id, enabled });
          },
        },
      },
    });
    try {
      h.resetSpies();
      const listRes = await h.request('GET', '/sm75/plugins');
      assert.equal(listRes.status, 200);
      assert.equal(listRes.json.ok, true);
      assert.equal(listRes.json.canManage, true);
      assert.equal(listRes.json.plugins.length, 2);

      const resOff = await h.request('POST', '/sm75/plugins/toggle', {
        body: { id: '@deepseek-ai/dsh-browser-bundle', enabled: false },
      });
      assert.equal(resOff.status, 200);
      assert.deepEqual(resOff.json, {
        ok: true,
        id: '@deepseek-ai/dsh-browser-bundle',
        enabled: false,
      });

      const resOn = await h.request('POST', '/sm75/plugins/toggle', {
        body: { id: '@deepseek-ai/dsh-browser-bundle', enabled: true },
      });
      assert.equal(resOn.status, 200);
      assert.deepEqual(toggleCalls, [
        { id: '@deepseek-ai/dsh-browser-bundle', enabled: false },
        { id: '@deepseek-ai/dsh-browser-bundle', enabled: true },
      ]);
      assert.equal(h.mutateCalls.length, 0, 'toggle must never call ctx.settings.mutate()');

      // Protected bundle rejected with 403
      const resProt = await h.request('POST', '/sm75/plugins/toggle', {
        body: { id: '@deepseek-ai/dsh-office-bundle', enabled: false },
      });
      assert.equal(resProt.status, 403);
      assert.equal(toggleCalls.length, 2);
      assert.equal(h.mutateCalls.length, 0);
    } finally {
      h.cleanup();
    }
  });

  test('rejects internal Cordis namespaces and unlisted plugin IDs with 403 and NEVER calls ctx.settings.mutate()', async () => {
    const toggleCalls = [];
    const h = await createWorkbenchHarness({
      config: { role: 'admin', ownsHost: true },
      services: {
        pluginManager: {
          async listBundles() {
            return [{ id: '@deepseek-ai/dsh-browser-bundle', enabled: true }];
          },
          async setBundleEnabled(id, enabled) {
            toggleCalls.push({ id, enabled });
          },
        },
      },
    });
    try {
      h.resetSpies();
      const forbiddenIds = [
        'llm-pi-ai',
        'sm75-workbench',
        'agent-default-model',
        'session-log-deepseek',
        'auxiliary-model-foo',
        'ui-settings-general',
        '@unknown/unlisted-bundle',
      ];
      for (const id of forbiddenIds) {
        const res = await h.request('POST', '/sm75/plugins/toggle', {
          body: { id, enabled: false },
        });
        assert.equal(res.status, 403, `expected 403 for plugin id=${id}`);
      }
      assert.equal(toggleCalls.length, 0, 'pluginManager.setBundleEnabled must not be called for forbidden/unlisted IDs');
      assert.equal(h.mutateCalls.length, 0, 'ctx.settings.mutate must NEVER be called for plugin toggles');

      // Invalid payload / path traversal / non-boolean enabled -> 400
      const badTraverse = await h.request('POST', '/sm75/plugins/toggle', {
        body: { id: '../escape', enabled: false },
      });
      assert.equal(badTraverse.status, 400);
      const badEnabled = await h.request('POST', '/sm75/plugins/toggle', {
        body: { id: '@deepseek-ai/dsh-browser-bundle', enabled: 'yes' },
      });
      assert.equal(badEnabled.status, 400);
    } finally {
      h.cleanup();
    }
  });

  test('enforces auth (401), admin role gate (403), and missing pluginManager (503)', async () => {
    // 1. Unauthenticated -> 401
    const hAdmin = await createWorkbenchHarness({
      config: { role: 'admin', ownsHost: true },
      services: {
        pluginManager: {
          async listBundles() { return [{ id: '@deepseek-ai/dsh-browser-bundle', enabled: true }]; },
          async setBundleEnabled() {},
        },
      },
    });
    try {
      const noAuth = await hAdmin.request('POST', '/sm75/plugins/toggle', {
        auth: false,
        body: { id: '@deepseek-ai/dsh-browser-bundle', enabled: false },
      });
      assert.equal(noAuth.status, 401);

      const wrongAuth = await hAdmin.request('POST', '/sm75/plugins/toggle', {
        auth: false,
        headers: { authorization: 'Bearer wrong-token-value' },
        body: { id: '@deepseek-ai/dsh-browser-bundle', enabled: false },
      });
      assert.equal(wrongAuth.status, 401);
    } finally {
      hAdmin.cleanup();
    }

    // 2. Non-admin worker -> 403 (even if ownsHost flag was misconfigured true, resolveOwnsHost fails closed)
    const userToggleCalls = [];
    const hUser = await createWorkbenchHarness({
      config: { role: 'user', ownsHost: true },
      services: {
        pluginManager: {
          async listBundles() { return [{ id: '@deepseek-ai/dsh-browser-bundle', enabled: true }]; },
          async setBundleEnabled(id, enabled) { userToggleCalls.push({ id, enabled }); },
        },
      },
    });
    try {
      hUser.resetSpies();
      const listRes = await hUser.request('GET', '/sm75/plugins');
      assert.equal(listRes.status, 200);
      assert.equal(listRes.json.canManage, false);

      const toggleRes = await hUser.request('POST', '/sm75/plugins/toggle', {
        body: { id: '@deepseek-ai/dsh-browser-bundle', enabled: false },
      });
      assert.equal(toggleRes.status, 403);
      assert.equal(userToggleCalls.length, 0);
      assert.equal(hUser.mutateCalls.length, 0);
    } finally {
      hUser.cleanup();
    }

    // 3. Missing pluginManager -> 503 and NEVER touches settings.mutate
    const hNoPm = await createWorkbenchHarness({
      config: { role: 'admin', ownsHost: true },
      services: {},
    });
    try {
      hNoPm.resetSpies();
      const res503 = await hNoPm.request('POST', '/sm75/plugins/toggle', {
        body: { id: '@deepseek-ai/dsh-browser-bundle', enabled: false },
      });
      assert.equal(res503.status, 503);
      assert.equal(hNoPm.mutateCalls.length, 0);
    } finally {
      hNoPm.cleanup();
    }

    // 4. Fallback to selectBundle when setBundleEnabled is absent
    const selectCalls = [];
    const hSelect = await createWorkbenchHarness({
      config: { role: 'admin', ownsHost: true },
      services: {
        pluginManager: {
          async listBundles() { return [{ id: '@deepseek-ai/dsh-git-bundle', enabled: false }]; },
          async selectBundle(id, enabled) { selectCalls.push({ id, enabled }); },
        },
      },
    });
    try {
      hSelect.resetSpies();
      const resSelect = await hSelect.request('POST', '/sm75/plugins/toggle', {
        body: { id: '@deepseek-ai/dsh-git-bundle', enabled: true },
      });
      assert.equal(resSelect.status, 200);
      assert.deepEqual(selectCalls, [{ id: '@deepseek-ai/dsh-git-bundle', enabled: true }]);
      assert.equal(hSelect.mutateCalls.length, 0);
    } finally {
      hSelect.cleanup();
    }
  });
});

// =============================================================================
// 3. /sm75/sessions CRUD
// =============================================================================
describe('sm75-workbench: /sm75/sessions CRUD', () => {
  test('GET /sm75/sessions returns sorted camelCase summaries with zero secrets or file paths', async () => {
    const secretSentinel = 'sk-sm75-never-leak-session-secret';
    const pathSentinel = '/tmp/private-workspace/sessions/sess-1.jsonl';

    const h = await createWorkbenchHarness({
      services: {
        sessions: {
          list() {
            return [
              {
                header: {
                  id: 'sess-older',
                  title: '  Older\nSession\r\nTitle  ',
                  createdAt: 1700000000000,
                },
                updatedAt: 1700000001000,
                messageCount: 3,
                filePath: pathSentinel,
                apiKey: secretSentinel,
                token: 'secret-tok-123',
              },
              {
                id: 'sess-newest',
                title: 'Newest Busy Session',
                createdAt: 1700000002000,
                updatedAt: 1700000009000,
                messages: [{ role: 'user' }, { role: 'assistant' }],
                cwd: '/tmp/another-secret-dir',
              },
              {
                id: 'sess-archived',
                title: 'Archived Session',
                createdAt: 1700000003000,
                updatedAt: 1700000005000,
                stats: { messageCount: 7 },
              },
            ];
          },
        },
        workspaceRegistry: {
          archivedSessionIds: new Set(['sess-archived']),
        },
      },
      waterfall: async (event, payload) => {
        if (event === 'workspace/session-activity' && payload.sessionId === 'sess-newest') {
          return [{ runId: 'run-1' }];
        }
        return [];
      },
    });
    try {
      const unauth = await h.request('GET', '/sm75/sessions', { auth: false });
      assert.equal(unauth.status, 401);

      const res = await h.request('GET', '/sm75/sessions');
      assert.equal(res.status, 200);
      assert.equal(res.json.ok, true);
      assert.equal(res.text.includes(secretSentinel), false, 'must never leak secrets');
      assert.equal(res.text.includes(pathSentinel), false, 'must never leak file paths');
      assert.equal(res.text.includes('/tmp/another-secret-dir'), false, 'must never leak cwd');
      assert.equal(res.text.includes('secret-tok-123'), false, 'must never leak tokens');

      assert.deepEqual(res.json.sessions, [
        {
          id: 'sess-newest',
          title: 'Newest Busy Session',
          createdAt: 1700000002000,
          updatedAt: 1700000009000,
          archived: false,
          busy: true,
          active: false,
          messageCount: 2,
        },
        {
          id: 'sess-archived',
          title: 'Archived Session',
          createdAt: 1700000003000,
          updatedAt: 1700000005000,
          archived: true,
          busy: false,
          active: false,
          messageCount: 7,
        },
        {
          id: 'sess-older',
          title: 'Older Session Title',
          createdAt: 1700000000000,
          updatedAt: 1700000001000,
          archived: false,
          busy: false,
          active: false,
          messageCount: 3,
        },
      ]);

      // Exact schema key check
      const expectedKeys = ['active', 'archived', 'busy', 'createdAt', 'id', 'messageCount', 'title', 'updatedAt'];
      for (const item of res.json.sessions) {
        assert.deepEqual(Object.keys(item).sort(), expectedKeys);
        assert.equal(item.active, false);
      }

      // Direct listSessionsSafe() check with Map input
      const direct = await listSessionsSafe(h.ctx);
      assert.equal(direct.length, 3);
    } finally {
      h.cleanup();
    }
  });

  test('listSessionsSafe normalizes epoch-seconds timestamps (< 1e12) to ms and reads projectionValues.title fallback', async () => {
    const h = await createWorkbenchHarness({
      services: {
        sessions: {
          list() {
            return [
              {
                id: 'sess-proj-sec',
                title: '',
                projectionValues: { title: '来自投影的会话标题' },
                createdAt: 1700000001,
                updatedAt: 1700000002,
                messageCount: 0,
              },
              {
                id: 'sess-ms-native',
                title: '毫秒时间戳会话',
                createdAt: 1700000003000,
                updatedAt: 1700000004000,
                messageCount: 1,
              },
            ];
          },
        },
      },
    });
    try {
      const res = await h.request('GET', '/sm75/sessions');
      assert.equal(res.status, 200);
      assert.deepEqual(res.json.sessions, [
        {
          id: 'sess-ms-native',
          title: '毫秒时间戳会话',
          createdAt: 1700000003000,
          updatedAt: 1700000004000,
          archived: false,
          busy: false,
          active: false,
          messageCount: 1,
        },
        {
          id: 'sess-proj-sec',
          title: '来自投影的会话标题',
          createdAt: 1700000001000,
          updatedAt: 1700000002000,
          archived: false,
          busy: false,
          active: false,
          messageCount: 0,
        },
      ]);
    } finally {
      h.cleanup();
    }
  });

  test('POST /sm75/sessions/new creates server session or falls back to client-reset mode', async () => {
    const createCalls = [];
    const hServer = await createWorkbenchHarness({
      services: {
        sessionController: {
          async createSession(opts) {
            createCalls.push(opts);
            return {
              header: {
                id: 'sess-created-01',
                title: opts.title || '',
                createdAt: 1700000100000,
              },
              updatedAt: 1700000100000,
            };
          },
        },
      },
    });
    try {
      const res = await hServer.request('POST', '/sm75/sessions/new', {
        body: { title: '分析报告草稿' },
      });
      assert.equal(res.status, 200);
      assert.deepEqual(createCalls, [{ title: '分析报告草稿' }]);
      assert.equal(res.json.ok, true);
      assert.equal(res.json.mode, 'server');
      assert.equal(res.json.id, 'sess-created-01');
      assert.deepEqual(res.json.session, {
        id: 'sess-created-01',
        title: '分析报告草稿',
        createdAt: 1700000100000,
        updatedAt: 1700000100000,
        archived: false,
        busy: false,
        active: false,
        messageCount: 0,
      });
    } finally {
      hServer.cleanup();
    }

    const hFallback = await createWorkbenchHarness({ services: {} });
    try {
      const res = await hFallback.request('POST', '/sm75/sessions/new', { body: {} });
      assert.equal(res.status, 200);
      assert.deepEqual(res.json, { ok: true, mode: 'client-reset' });
    } finally {
      hFallback.cleanup();
    }
  });

  test('PATCH /sm75/sessions/:id updates title and archived and rejects traversal or invalid IDs with 400', async () => {
    const renameCalls = [];
    const archiveCalls = [];
    const unarchiveCalls = [];
    const archivedSet = new Set();

    const h = await createWorkbenchHarness({
      services: {
        sessions: {
          list() {
            return [
              { id: 'sess-alpha', title: 'Initial', createdAt: 1700000001000, updatedAt: 1700000002000 },
            ];
          },
          async rename(id, title) {
            renameCalls.push({ id, title });
          },
        },
        workspaceRegistry: {
          archivedSessionIds: archivedSet,
          async archiveSession(id, opts) {
            archiveCalls.push({ id, opts });
            archivedSet.add(id);
          },
          async unarchiveSession(id) {
            unarchiveCalls.push({ id });
            archivedSet.delete(id);
          },
        },
      },
    });
    try {
      // Update both title and archived: true
      const patch1 = await h.request('PATCH', '/sm75/sessions/sess-alpha', {
        body: { title: '重命名会话', archived: true },
      });
      assert.equal(patch1.status, 200);
      assert.deepEqual(patch1.json, {
        ok: true,
        id: 'sess-alpha',
        title: '重命名会话',
        archived: true,
      });
      assert.deepEqual(renameCalls, [{ id: 'sess-alpha', title: '重命名会话' }]);
      assert.deepEqual(archiveCalls, [{ id: 'sess-alpha', opts: { stopActivity: false } }]);

      // Unarchive
      const patch2 = await h.request('PATCH', '/sm75/sessions/sess-alpha', {
        body: { archived: false },
      });
      assert.equal(patch2.status, 200);
      assert.equal(patch2.json.archived, false);
      assert.deepEqual(unarchiveCalls, [{ id: 'sess-alpha' }]);

      // Path traversal & invalid session IDs -> 400
      const badUrls = [
        '/sm75/sessions/../x',
        '/sm75/sessions/..%2Fx',
        '/sm75/sessions/..',
        '/sm75/sessions/.',
        '/sm75/sessions/foo..bar',
        '/sm75/sessions/__proto__',
        '/sm75/sessions/sub/nested',
        '/sm75/sessions/bad%00id',
        '/sm75/sessions/bad$id',
      ];
      for (const badUrl of badUrls) {
        const res = await h.request('PATCH', badUrl, { body: { title: 'Valid' } });
        assert.equal(res.status, 400, `expected 400 for PATCH ${badUrl}`);
      }

      // Invalid request bodies -> 400
      assert.equal(
        (await h.request('PATCH', '/sm75/sessions/sess-alpha', { body: {} })).status,
        400,
      );
      assert.equal(
        (await h.request('PATCH', '/sm75/sessions/sess-alpha', { body: { title: '   ' } })).status,
        400,
      );
      assert.equal(
        (await h.request('PATCH', '/sm75/sessions/sess-alpha', { body: { title: 'bad\nline' } })).status,
        400,
      );
      assert.equal(
        (await h.request('PATCH', '/sm75/sessions/sess-alpha', { body: { archived: 'true' } })).status,
        400,
      );

      // Missing session -> 404
      const notFound = await h.request('PATCH', '/sm75/sessions/sess-missing', {
        body: { title: 'Ghost' },
      });
      assert.equal(notFound.status, 404);
    } finally {
      h.cleanup();
    }
  });

  test('DELETE /sm75/sessions/:id returns 409 when busy and deletes/archives cleanly when idle', async () => {
    let busySessionId = 'sess-busy';
    const archiveCalls = [];
    const deleteCalls = [];

    const hArchive = await createWorkbenchHarness({
      services: {
        workspaceRegistry: {
          async archiveSession(id, opts) {
            archiveCalls.push({ id, opts });
          },
        },
      },
      waterfall: async (event, payload) => {
        if (event === 'workspace/session-activity' && payload.sessionId === busySessionId) {
          return [{ runId: 'active-run' }];
        }
        return [];
      },
    });
    try {
      // Busy -> 409
      const busyRes = await hArchive.request('DELETE', '/sm75/sessions/sess-busy');
      assert.equal(busyRes.status, 409);
      assert.equal(archiveCalls.length, 0);

      // Traversal & embedded double-dot -> 400
      const badRes = await hArchive.request('DELETE', '/sm75/sessions/..%2Fescape');
      assert.equal(badRes.status, 400);
      const badDotDotRes = await hArchive.request('DELETE', '/sm75/sessions/foo..bar');
      assert.equal(badDotDotRes.status, 400);

      // Idle -> 200 via archiveSession
      busySessionId = '';
      const okRes = await hArchive.request('DELETE', '/sm75/sessions/sess-busy');
      assert.equal(okRes.status, 200);
      assert.deepEqual(okRes.json, { ok: true, id: 'sess-busy', deleted: true });
      assert.deepEqual(archiveCalls, [{ id: 'sess-busy', opts: { stopActivity: false } }]);
    } finally {
      hArchive.cleanup();
    }

    // Fallback to sessions.delete when workspaceRegistry.archiveSession is absent
    const hDelete = await createWorkbenchHarness({
      services: {
        sessions: {
          async delete(id) {
            deleteCalls.push(id);
          },
        },
      },
      waterfall: async () => [],
    });
    try {
      const okDel = await hDelete.request('DELETE', '/sm75/sessions/sess-idle');
      assert.equal(okDel.status, 200);
      assert.deepEqual(okDel.json, { ok: true, id: 'sess-idle', deleted: true });
      assert.deepEqual(deleteCalls, ['sess-idle']);
    } finally {
      hDelete.cleanup();
    }
  });
});

// =============================================================================
// 4. sm75-brand/lib/client.js Bridge Verification (isolated vm DOM + Cordis)
// =============================================================================
function createFakeClock() {
  let now = 0;
  let nextId = 1;
  const timers = new Map();

  function setTimeoutFn(fn, delay = 0) {
    const id = nextId++;
    timers.set(id, { id, fn, runAt: now + Math.max(0, Number(delay) || 0) });
    return id;
  }

  function clearTimeoutFn(id) {
    timers.delete(id);
  }

  function advance(ms) {
    const target = now + ms;
    while (true) {
      let next = null;
      for (const timer of timers.values()) {
        if (timer.runAt <= target && (!next || timer.runAt < next.runAt)) {
          next = timer;
        }
      }
      if (!next) break;
      timers.delete(next.id);
      now = next.runAt;
      next.fn();
    }
    now = target;
  }

  function clearAll() {
    timers.clear();
  }

  return { setTimeout: setTimeoutFn, clearTimeout: clearTimeoutFn, advance, clearAll };
}

function createBrandBridgeHarness({
  embedded = true,
  initialLocale = 'en',
  initialSessions = [],
  initialWorkspaces = [{ id: 'ws-main', isDefault: true, archivedSessionIds: [] }],
  initialRightSidebarOpen = false,
} = {}) {
  const clock = createFakeClock();
  const origin = 'http://127.0.0.1:1616';
  const postedMessages = [];
  const domQueries = [];
  const headStyles = [];
  const storageMap = new Map();

  const makeStyleObj = () => {
    const props = new Map();
    return {
      colorScheme: '',
      backgroundColor: '',
      display: '',
      setProperty(k, v) { props.set(k, String(v)); },
      getPropertyValue(k) { return props.get(k) || ''; },
      _props: props,
    };
  };

  const makeElement = (tag) => {
    const attrs = new Map();
    const el = {
      tagName: String(tag).toUpperCase(),
      dataset: {},
      style: makeStyleObj(),
      textContent: '',
      lang: 'en',
      setAttribute(k, v) { attrs.set(k, String(v)); },
      getAttribute(k) { return attrs.has(k) ? attrs.get(k) : null; },
      removeAttribute(k) { attrs.delete(k); },
      querySelectorAll() { return []; },
      closest() { return null; },
      click() {},
      remove() {
        const idx = headStyles.indexOf(el);
        if (idx >= 0) headStyles.splice(idx, 1);
      },
      _attrs: attrs,
    };
    return el;
  };

  const docElement = makeElement('html');
  const winListeners = new Map();
  const docListeners = new Map();

  const addListener = (map, type, fn) => {
    if (!map.has(type)) map.set(type, new Set());
    map.get(type).add(fn);
  };
  const removeListener = (map, type, fn) => {
    map.get(type)?.delete(fn);
  };

  const parentObj = {
    postMessage(payload, targetOrigin) {
      postedMessages.push({
        payload: JSON.parse(JSON.stringify(payload)),
        targetOrigin: String(targetOrigin),
      });
    },
  };

  const documentObj = {
    documentElement: docElement,
    head: {
      querySelector(sel) {
        domQueries.push({ method: 'head.querySelector', sel });
        if (sel.includes('data-sm75-embedded-chrome')) {
          return headStyles.find((s) => s.dataset.sm75EmbeddedChrome === '1') || null;
        }
        return null;
      },
      appendChild(node) {
        headStyles.push(node);
        return node;
      },
      addEventListener() {},
      removeEventListener() {},
    },
    body: {
      append() {},
    },
    styleSheets: [],
    cookie: '',
    createElement(tag) {
      return makeElement(tag);
    },
    querySelector(sel) {
      domQueries.push({ method: 'document.querySelector', sel });
      return null;
    },
    querySelectorAll(sel) {
      domQueries.push({ method: 'document.querySelectorAll', sel });
      return [];
    },
    dispatchEvent(ev) {
      for (const fn of docListeners.get(ev.type) || []) fn(ev);
      return true;
    },
    addEventListener(type, fn) {
      addListener(docListeners, type, fn);
    },
    removeEventListener(type, fn) {
      removeListener(docListeners, type, fn);
    },
  };

  let loadedPlugin = null;
  const locationObj = { origin, search: '', pathname: '/dsh/w/ws-main/' };

  const sandbox = {
    __SM75_EMBEDDED__: embedded,
    document: documentObj,
    location: locationObj,
    localStorage: {
      getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
      setItem: (k, v) => { storageMap.set(k, String(v)); },
      removeItem: (k) => { storageMap.delete(k); },
    },
    CustomEvent: class CustomEvent {
      constructor(type, init = {}) {
        this.type = type;
        this.detail = init.detail;
      }
    },
    Element: class Element {},
    MutationObserver: class MutationObserver {
      observe() {}
      disconnect() {}
    },
    URLSearchParams,
    setTimeout: clock.setTimeout,
    clearTimeout: clock.clearTimeout,
    addEventListener(type, fn) {
      addListener(winListeners, type, fn);
    },
    removeEventListener(type, fn) {
      removeListener(winListeners, type, fn);
    },
    getComputedStyle() {
      return { display: 'block', visibility: 'visible' };
    },
    __ModuleLoader__: {
      load(def) {
        loadedPlugin = def;
      },
    },
  };
  sandbox.window = sandbox;
  sandbox.self = sandbox;
  sandbox.top = embedded ? parentObj : sandbox;
  sandbox.parent = embedded ? parentObj : sandbox;

  const source = fs.readFileSync(BRAND_CLIENT_PATH, 'utf8');
  const vmCtx = vm.createContext(sandbox);
  vm.runInContext(source, vmCtx, { filename: 'sm75-brand/lib/client.js' });
  assert.ok(loadedPlugin && loadedPlugin.id === 'sm75-brand');

  const pluginExports = loadedPlugin.factory((dep) => {
    if (dep === 'react') {
      return {
        createElement: (type, props, ...children) => ({ type, props, children }),
        useState: (init) => [init, () => {}],
      };
    }
    throw new Error(`Unexpected require(${dep})`);
  });

  // Cordis mock services
  let currentLocale = initialLocale;
  const localeSetCalls = [];
  let activePanelId = null;
  let rightOpen = initialRightSidebarOpen;
  let sessionsListState = [...initialSessions];
  let workspacesState = [...initialWorkspaces];
  const sessionsSubscribers = new Set();
  const workspacesSubscribers = new Set();
  const effectCleanups = [];
  const calls = {
    selectPanel: [],
    openRightbar: [],
    closeRightbar: [],
    startSession: [],
    open: [],
    renameSession: [],
    archiveSession: [],
    setTheme: [],
  };

  const services = {
    locale: {
      getLocale: () => currentLocale,
      setLocale: (lang) => {
        localeSetCalls.push(lang);
        currentLocale = lang;
      },
    },
    sessions: {
      list: {
        getSnapshot: () => ({ items: sessionsListState }),
        subscribe: (fn) => {
          sessionsSubscribers.add(fn);
          return () => sessionsSubscribers.delete(fn);
        },
      },
    },
    workspaces: {
      list: {
        getSnapshot: () => ({ workspaces: workspacesState }),
        subscribe: (fn) => {
          workspacesSubscribers.add(fn);
          return () => workspacesSubscribers.delete(fn);
        },
      },
    },
    uiWorkspace: {
      startSession: (wsId, opts) => {
        calls.startSession.push({ wsId, opts });
      },
      open: (sessionId) => {
        calls.open.push(sessionId);
      },
      renameSession: (sessionId, title) => {
        calls.renameSession.push({ sessionId, title });
      },
      archiveSession: (sessionId) => {
        calls.archiveSession.push(sessionId);
      },
    },
  };

  const cordisCtx = {
    slots: {
      inject(_name, fn) { if (typeof fn === 'function') fn(); },
      register() { return () => {}; },
      entries() { return [{ options: { id: 'files', label: 'Files' } }]; },
    },
    layout: {
      panelInfo: {
        getSnapshot: () => ({ activePanelId }),
        subscribe: () => () => {},
      },
      rightbarInfo: {
        getSnapshot: () => ({ open: rightOpen }),
        subscribe: () => () => {},
      },
      selectPanel(id) {
        calls.selectPanel.push(id);
        activePanelId = id;
      },
      openRightbar(track, fullscreen, instant) {
        calls.openRightbar.push({ track, fullscreen, instant });
        rightOpen = true;
      },
      closeRightbar(instant) {
        calls.closeRightbar.push({ instant });
        rightOpen = false;
      },
    },
    theme: {
      getTheme: () => ({ active: { colorScheme: 'dark' } }),
      setTheme: (mode) => { calls.setTheme.push(mode); },
    },
    locale: services.locale,
    on: () => () => {},
    get: (name) => services[name] || null,
    effect(fn) {
      const cleanup = fn();
      if (typeof cleanup === 'function') effectCleanups.push(cleanup);
    },
  };

  pluginExports.apply(cordisCtx);

  function dispatchHostMessage(data, { eventOrigin = origin, sourceObj = parentObj } = {}) {
    for (const fn of winListeners.get('message') || []) {
      fn({ origin: eventOrigin, source: sourceObj, data });
    }
  }

  function updateSessions(nextSessions) {
    sessionsListState = [...nextSessions];
    for (const fn of sessionsSubscribers) fn();
  }

  function updateWorkspaces(nextWorkspaces) {
    workspacesState = [...nextWorkspaces];
    for (const fn of workspacesSubscribers) fn();
  }

  function dispose() {
    while (effectCleanups.length) {
      const fn = effectCleanups.pop();
      fn();
    }
    clock.clearAll();
  }

  return {
    sandbox,
    documentObj,
    headStyles,
    postedMessages,
    domQueries,
    localeSetCalls,
    calls,
    clock,
    dispatchHostMessage,
    updateSessions,
    updateWorkspaces,
    setActivePanel: (id) => { activePanelId = id; },
    dispose,
  };
}

describe('sm75-brand/lib/client.js: embedded chrome, locale & postMessage bridge', () => {
  test('embedded chrome injects --dsh-sidebar-width: 0px and hides left sidebar without hiding [data-sidebar="right"]', () => {
    const h = createBrandBridgeHarness({ embedded: true });
    try {
      assert.equal(h.documentObj.documentElement.getAttribute('data-sm75-embedded'), '1');
      assert.equal(h.headStyles.length, 1, 'must inject exactly one embedded chrome style element');
      const css = h.headStyles[0].textContent;

      assert.match(css, /--dsh-sidebar-width:\s*0px;/);
      assert.match(css, /--sidebar-left-width:\s*0px;/);
      assert.match(css, /\[data-sidebar="left"\]/);
      assert.match(css, /aside:has\(\[data-slot="sidebar\.workspaces"\]\)/);
      assert.match(css, /display:\s*none\s*!important;/);

      // Right sidebar must NEVER be targeted or hidden by embedded chrome CSS.
      assert.equal(
        css.includes('[data-sidebar="right"]'),
        false,
        'embedded chrome CSS must never hide [data-sidebar="right"]',
      );

      // Cleanup removes style element cleanly.
      h.dispose();
      assert.equal(h.headStyles.length, 0);
    } finally {
      h.dispose();
    }

    // Standalone mode must NOT inject embedded chrome style.
    const standalone = createBrandBridgeHarness({ embedded: false });
    try {
      assert.equal(standalone.documentObj.documentElement.getAttribute('data-sm75-embedded'), '0');
      assert.equal(standalone.headStyles.length, 0);
    } finally {
      standalone.dispose();
    }
  });

  test('forces zh locale via ctx.locale.setLocale("zh") and sets document.documentElement.lang = "zh-CN"', () => {
    const fromEn = createBrandBridgeHarness({ embedded: true, initialLocale: 'en' });
    try {
      assert.equal(fromEn.documentObj.documentElement.lang, 'zh-CN');
      assert.deepEqual(fromEn.localeSetCalls, ['zh']);
    } finally {
      fromEn.dispose();
    }

    // Already zh: still enforces html lang="zh-CN" without redundant setLocale call
    const alreadyZh = createBrandBridgeHarness({ embedded: true, initialLocale: 'zh' });
    try {
      assert.equal(alreadyZh.documentObj.documentElement.lang, 'zh-CN');
      assert.deepEqual(alreadyZh.localeSetCalls, []);
    } finally {
      alreadyZh.dispose();
    }
  });

  test('emits sm75:sessions-updated when sessions.list or workspaces.list changes and deduplicates snapshots', () => {
    const h = createBrandBridgeHarness({
      embedded: true,
      initialSessions: [
        {
          id: 's-1',
          title: 'Initial Chat',
          // Epoch seconds (< 1e12) must normalize to milliseconds (* 1000).
          createdAt: 1700000001,
          updatedAt: 1700000002,
          messageCount: 2,
          retainedBy: { mainView: 1 },
        },
        {
          // Inactive session whose title lives only in projectionValues.title must be retained.
          id: 's-proj-inactive',
          title: '',
          projectionValues: { title: '投影标题会话' },
          createdAt: 1700000001500,
          updatedAt: 1700000001500,
          messageCount: 0,
        },
        {
          id: 's-blank-inactive',
          title: '',
          createdAt: 1700000001200,
          updatedAt: 1700000001200,
          messageCount: 0,
        },
      ],
    });
    try {
      // Initial mount posts sm75:dsh-ready, sm75:dsh-state, sm75:sessions-updated
      const initialUpdates = h.postedMessages.filter((m) => m.payload?.type === 'sm75:sessions-updated');
      assert.equal(initialUpdates.length, 1);
      assert.equal(initialUpdates[0].targetOrigin, 'http://127.0.0.1:1616');
      assert.equal(initialUpdates[0].payload.activeSessionId, 's-1');
      assert.deepEqual(initialUpdates[0].payload.sessions, [
        {
          id: 's-1',
          title: 'Initial Chat',
          createdAt: 1700000001000,
          updatedAt: 1700000002000,
          archived: false,
          busy: false,
          active: true,
          messageCount: 2,
        },
        {
          id: 's-proj-inactive',
          title: '投影标题会话',
          createdAt: 1700000001500,
          updatedAt: 1700000001500,
          archived: false,
          busy: false,
          active: false,
          messageCount: 0,
        },
      ]);

      // Trigger sessions.list update with a new active session (ms timestamps) + older session
      h.postedMessages.length = 0;
      h.updateSessions([
        {
          id: 's-1',
          title: 'Initial Chat',
          createdAt: 1700000001000,
          updatedAt: 1700000002000,
          messageCount: 2,
        },
        {
          id: 's-2',
          title: '新对话',
          createdAt: 1700000003000,
          updatedAt: 1700000004000,
          messageCount: 1,
          busy: true,
          retainedBy: { mainView: 2 },
        },
      ]);
      // Debounced at 150ms
      h.clock.advance(160);
      const afterAdd = h.postedMessages.filter((m) => m.payload?.type === 'sm75:sessions-updated');
      assert.equal(afterAdd.length, 1);
      assert.equal(afterAdd[0].payload.activeSessionId, 's-2');
      assert.deepEqual(
        afterAdd[0].payload.sessions.map((s) => ({
          id: s.id,
          title: s.title,
          createdAt: s.createdAt,
          updatedAt: s.updatedAt,
          busy: s.busy,
          active: s.active,
        })),
        [
          {
            id: 's-2',
            title: '新对话',
            createdAt: 1700000003000,
            updatedAt: 1700000004000,
            busy: true,
            active: true,
          },
          {
            id: 's-1',
            title: 'Initial Chat',
            createdAt: 1700000001000,
            updatedAt: 1700000002000,
            busy: false,
            active: false,
          },
        ],
      );

      // Identical snapshot does not emit duplicate event
      h.postedMessages.length = 0;
      h.updateSessions([
        {
          id: 's-1',
          title: 'Initial Chat',
          createdAt: 1700000001000,
          updatedAt: 1700000002000,
          messageCount: 2,
        },
        {
          id: 's-2',
          title: '新对话',
          createdAt: 1700000003000,
          updatedAt: 1700000004000,
          messageCount: 1,
          busy: true,
          retainedBy: { mainView: 2 },
        },
      ]);
      h.clock.advance(200);
      assert.equal(
        h.postedMessages.filter((m) => m.payload?.type === 'sm75:sessions-updated').length,
        0,
      );

      // Archiving s-1 via workspaces.list removes it from active non-archived list and emits update
      h.updateWorkspaces([{ id: 'ws-main', isDefault: true, archivedSessionIds: ['s-1'] }]);
      h.clock.advance(200);
      const afterArchive = h.postedMessages.filter((m) => m.payload?.type === 'sm75:sessions-updated');
      assert.equal(afterArchive.length, 1);
      assert.deepEqual(afterArchive[0].payload.sessions.map((s) => s.id), ['s-2']);
    } finally {
      h.dispose();
    }
  });

  test('handles newSession, selectSession, renameSession, archiveSession, and toggleRightSidebar via Cordis APIs without touching hidden sidebar DOM', () => {
    const h = createBrandBridgeHarness({ embedded: true, initialRightSidebarOpen: false });
    try {
      // Clear mount-time queries & messages so we strictly verify command execution touches zero DOM.
      h.domQueries.length = 0;
      h.postedMessages.length = 0;

      // Cross-origin message must be ignored completely.
      h.dispatchHostMessage(
        { type: 'sm75:cmd', action: 'newSession' },
        { eventOrigin: 'https://evil.invalid' },
      );
      assert.equal(h.calls.startSession.length, 0);

      // 1. newSession (while a panel is open -> clears panel, calls uiWorkspace.startSession with default workspaceId)
      h.setActivePanel('files');
      h.dispatchHostMessage({ type: 'sm75:cmd', action: 'newSession' });
      assert.deepEqual(h.calls.selectPanel, [null]);
      assert.deepEqual(h.calls.startSession, [{ wsId: 'ws-main', opts: undefined }]);

      // 2. selectSession -> calls uiWorkspace.open(sessionId)
      h.dispatchHostMessage({ type: 'sm75:cmd', action: 'selectSession', sessionId: 'sess-42' });
      assert.deepEqual(h.calls.open, ['sess-42']);

      // 3. renameSession -> calls uiWorkspace.renameSession(sessionId, sanitizedTitle)
      h.dispatchHostMessage({
        type: 'sm75:cmd',
        action: 'renameSession',
        sessionId: 'sess-42',
        title: '  新标题\n第一行  ',
      });
      assert.deepEqual(h.calls.renameSession, [{ sessionId: 'sess-42', title: '新标题 第一行' }]);

      // 4. archiveSession -> calls uiWorkspace.archiveSession(sessionId)
      h.dispatchHostMessage({ type: 'sm75:cmd', action: 'archiveSession', sessionId: 'sess-42' });
      assert.deepEqual(h.calls.archiveSession, ['sess-42']);

      // 5. toggleRightSidebar open -> close via ctx.layout.openRightbar / closeRightbar
      h.dispatchHostMessage({ type: 'sm75:cmd', action: 'toggleRightSidebar', track: 'files' });
      assert.deepEqual(h.calls.openRightbar, [{ track: 'files', fullscreen: false, instant: false }]);
      const openedState = h.postedMessages.findLast((m) => m.payload?.type === 'sm75:dsh-state');
      assert.equal(openedState?.payload?.rightSidebarOpen, true);

      h.dispatchHostMessage({ type: 'sm75:cmd', action: 'toggleRightSidebar' });
      assert.deepEqual(h.calls.closeRightbar, [{ instant: false }]);
      const closedState = h.postedMessages.findLast((m) => m.payload?.type === 'sm75:dsh-state');
      assert.equal(closedState?.payload?.rightSidebarOpen, false);

      // Advance delayed state/session timers and verify zero DOM queries throughout all 5 commands!
      h.clock.advance(300);
      assert.deepEqual(
        h.domQueries,
        [],
        'all session and right-sidebar commands must use Cordis APIs without touching hidden sidebar DOM',
      );
    } finally {
      h.dispose();
    }
  });
});

// =============================================================================
// 5. sanitizeProviderForDsh & normalizeModelUpdatePayload model name invariants (beta6)
// =============================================================================
describe('sm75-workbench: sanitizeProviderForDsh & normalizeModelUpdatePayload model name invariants', () => {
  test('sanitizeProviderForDsh emits name matching model id when omitted/blank and preserves explicit name', () => {
    const sanitized = sanitizeProviderForDsh(
      {
        apiKeyEnv: 'SM75_ENGINE_KEY',
        api: 'openai-completions',
        baseURL: 'http://127.0.0.1:8000/v1',
        models: [
          {
            id: 'Qwen4-35B-A3B-NVFP4',
            input: ['text', 'video', 'image'],
            reasoning: true,
            defaultReasoningEffort: 'high',
          },
          {
            id: 'Qwen3.8-27B-NVFP4',
            name: '   ',
            input: ['text'],
          },
          {
            id: 'Muse-Glimmer-1.5-30B-NVFP4',
            name: '  Muse Glimmer Custom  ',
            input: ['text'],
          },
        ],
      },
      'qwen4',
    );

    assert.equal(sanitized.models.length, 3);
    assert.equal(sanitized.models[0].id, 'Qwen4-35B-A3B-NVFP4');
    assert.equal(sanitized.models[0].name, 'Qwen4-35B-A3B-NVFP4');
    assert.notEqual(sanitized.models[0].name, 'sm75-local');
    assert.deepEqual(sanitized.models[0].input, ['text', 'image']);
    assert.equal('reasoning' in sanitized.models[0], false);
    assert.equal('defaultReasoningEffort' in sanitized.models[0], false);

    assert.equal(sanitized.models[1].id, 'Qwen3.8-27B-NVFP4');
    assert.equal(sanitized.models[1].name, 'Qwen3.8-27B-NVFP4');

    assert.equal(sanitized.models[2].id, 'Muse-Glimmer-1.5-30B-NVFP4');
    assert.equal(sanitized.models[2].name, 'Muse Glimmer Custom');
  });

  test('normalizeModelUpdatePayload shorthand & full forms always emit name so DSH never falls back to sm75-local', () => {
    const allowed = new Set(['http://127.0.0.1:8000/v1']);
    const currentCfg = createDefaultConfig({
      provider: {
        apiKeyEnv: 'SM75_ENGINE_KEY',
        api: 'openai-completions',
        baseURL: 'http://127.0.0.1:8000/v1',
        models: [{ id: 'Old-Model', input: ['text'], contextWindow: 65536 }],
      },
    });

    // Shorthand form: { model: ... }
    const shorthand = normalizeModelUpdatePayload(
      { model: 'Qwen4-35B-A3B-NVFP4', arch: 'qwen4' },
      currentCfg,
      allowed,
    );
    assert.equal(shorthand.defaultModel.provider, 'sm75-local');
    assert.equal(shorthand.defaultModel.model, 'Qwen4-35B-A3B-NVFP4');
    assert.equal(shorthand.provider.models.length, 1);
    assert.equal(shorthand.provider.models[0].id, 'Qwen4-35B-A3B-NVFP4');
    assert.equal(shorthand.provider.models[0].name, 'Qwen4-35B-A3B-NVFP4');
    assert.notEqual(shorthand.provider.models[0].name, 'sm75-local');
    assert.equal(shorthand.provider.models[0].contextWindow, 65536);

    // Full form without explicit model.name -> defaults name to model.id
    const fullOmittedName = normalizeModelUpdatePayload(
      {
        provider: {
          apiKeyEnv: 'SM75_ENGINE_KEY',
          api: 'openai-completions',
          baseURL: 'http://127.0.0.1:8000/v1',
          models: [{ id: 'Muse-Glimmer-1.5-30B-NVFP4', input: ['text'] }],
        },
        defaultModel: {
          provider: 'sm75-local',
          model: 'Muse-Glimmer-1.5-30B-NVFP4',
        },
      },
      currentCfg,
      allowed,
    );
    assert.equal(fullOmittedName.provider.models[0].id, 'Muse-Glimmer-1.5-30B-NVFP4');
    assert.equal(fullOmittedName.provider.models[0].name, 'Muse-Glimmer-1.5-30B-NVFP4');

    // Full form with explicit model.name -> preserves trimmed explicit name
    const fullExplicitName = normalizeModelUpdatePayload(
      {
        provider: {
          apiKeyEnv: 'SM75_ENGINE_KEY',
          api: 'openai-completions',
          baseURL: 'http://127.0.0.1:8000/v1',
          models: [{ id: 'Qwen3.8-27B-NVFP4', name: 'Qwen3.8 Display', input: ['text'] }],
        },
        defaultModel: {
          provider: 'sm75-local',
          model: 'Qwen3.8-27B-NVFP4',
        },
      },
      currentCfg,
      allowed,
    );
    assert.equal(fullExplicitName.provider.models[0].id, 'Qwen3.8-27B-NVFP4');
    assert.equal(fullExplicitName.provider.models[0].name, 'Qwen3.8 Display');
  });
});
