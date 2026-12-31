#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Lightweight per-user/workspace DSH 0.4.0-rc.2 worker launcher.
// Invoked by Rust `sm75-console` with isolated SM75_DSH_* environment variables.
// Never writes API keys or control keys to settings.yaml, patch JSON, argv, or logs.

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';

export const HARNESS_VERSION = '0.4.0-rc.2';
export const WELCOME_NOTICE_VERSION = '2026-09-28.1';
export const DEFAULT_DSH_BASE = '/opt/harness/node_modules';
export const DEFAULT_READY_TIMEOUT_MS = 60_000;
const ALLOWED_MODALITIES = new Set(['text', 'image']);
const TOKEN_RE = /[?&]token=([A-Za-z0-9_-]+)/g;
const PERSONA_PREFIX =
  '你是 Ultra 工作台中的智能体。除非用户明确要求其他语言，默认使用简体中文回应，包括进度、工具失败和权限说明。代码、命令及错误标识保留原文；不得把工具失败描述为任务已完成。';

function parseBool(raw, fallback = false) {
  if (raw === undefined || raw === null || String(raw).trim() === '') return fallback;
  const v = String(raw).trim().toLowerCase();
  if (['1', 'true', 'yes', 'on'].includes(v)) return true;
  if (['0', 'false', 'no', 'off'].includes(v)) return false;
  return fallback;
}

export function filterDshInputModalities(input, allowImage = false) {
  if (Array.isArray(input)) {
    const filtered = [...new Set(input.filter(m => ALLOWED_MODALITIES.has(m)))];
    return filtered.length ? filtered : ['text'];
  }
  return allowImage ? ['text', 'image'] : ['text'];
}

export function normalizeLoopbackEngineUrl(raw) {
  if (typeof raw !== 'string' || !raw.trim()) {
    throw new Error('SM75_DSH_ENGINE_URL is required');
  }
  let parsed;
  try {
    parsed = new URL(raw.trim());
  } catch {
    throw new Error('SM75_DSH_ENGINE_URL is not a valid URL');
  }
  if (parsed.protocol !== 'http:' || parsed.hostname !== '127.0.0.1') {
    throw new Error('SM75_DSH_ENGINE_URL must use http://127.0.0.1');
  }
  if (parsed.search || parsed.hash || parsed.username || parsed.password) {
    throw new Error('SM75_DSH_ENGINE_URL must not contain credentials, query, or fragment');
  }
  const portNum = parsed.port ? Number(parsed.port) : 80;
  if (!Number.isInteger(portNum) || portNum < 1 || portNum > 65535) {
    throw new Error('SM75_DSH_ENGINE_URL port must be in 1..65535');
  }
  const cleanPath = parsed.pathname.replace(/\/+$/, '');
  const finalPath = cleanPath === '' ? '/v1' : cleanPath;
  if (finalPath !== '/v1' && finalPath !== '/internal/dsh-v1') {
    throw new Error('SM75_DSH_ENGINE_URL path must be /, /v1, or /internal/dsh-v1');
  }
  return `http://127.0.0.1:${portNum}${finalPath}`;
}

function assertSafeAbsDir(raw, envName) {
  if (typeof raw !== 'string' || !raw.trim()) {
    throw new Error(`${envName} is required`);
  }
  if (/[\0\r\n]/.test(raw)) {
    throw new Error(`${envName} contains invalid control characters`);
  }
  if (!path.isAbsolute(raw)) {
    throw new Error(`${envName} must be an absolute path`);
  }
  return path.resolve(raw);
}

function isSameOrInside(parentDir, childDir) {
  const rel = path.relative(parentDir, childDir);
  if (rel === '') return true;
  return !rel.startsWith('..') && !path.isAbsolute(rel);
}

export function deriveThinkingConfig(model, archHint = '') {
  const key = `${archHint} ${model}`.toLowerCase();
  if (key.includes('muse') || key.includes('glimmer')) {
    return {
      reasoning: 'xhigh',
      modelExtra: {
        reasoningEfforts: {off: null, low: 'low', medium: 'medium', high: 'high', xhigh: 'xhigh'},
        compat: {
          thinkingFormat: 'chat-template',
          chatTemplateKwargs: {
            enable_thinking: {$var: 'thinking.enabled'},
            reasoning_effort: {$var: 'thinking.effort', omitWhenOff: true},
          },
        },
      },
    };
  }
  if (key.includes('qwen4')) {
    return {
      reasoning: 'high',
      modelExtra: {
        reasoningEfforts: {off: null, low: 'low', high: 'high', xhigh: 'xhigh'},
        compat: {
          thinkingFormat: 'chat-template',
          chatTemplateKwargs: {
            enable_thinking: {$var: 'thinking.enabled'},
            reasoning_effort: {$var: 'thinking.effort', omitWhenOff: true},
          },
        },
      },
    };
  }
  return {
    reasoning: 'high',
    modelExtra: {
      reasoningEfforts: {off: null, low: 'low', medium: 'medium', high: 'high'},
      compat: {
        thinkingFormat: 'qwen-chat-template',
        thinkingTokenBudgetField: 'thinking_token_budget',
      },
    },
  };
}

function normalizePublicBase(raw) {
  if (raw === undefined || raw === null || String(raw).trim() === '') return '';
  const trimmed = String(raw).trim();
  if (/[\0\r\n\\]/.test(trimmed) || !trimmed.startsWith('/') || trimmed.startsWith('//') || trimmed.includes('..')) {
    throw new Error('SM75_DSH_PUBLIC_BASE must be a safe root-relative path');
  }
  if (!/^\/[A-Za-z0-9_/-]*$/.test(trimmed)) {
    throw new Error('SM75_DSH_PUBLIC_BASE contains invalid characters');
  }
  const clean = trimmed.replace(/\/+$/, '');
  return clean === '' ? '/' : clean;
}

export function buildWorkerConfig(env = process.env) {
  const homeDir = assertSafeAbsDir(env.SM75_DSH_HOME, 'SM75_DSH_HOME');
  const workspaceDir = assertSafeAbsDir(env.SM75_DSH_WORKSPACE, 'SM75_DSH_WORKSPACE');
  if (isSameOrInside(homeDir, workspaceDir) || isSameOrInside(workspaceDir, homeDir)) {
    throw new Error('SM75_DSH_HOME and SM75_DSH_WORKSPACE must be strictly disjoint directories');
  }
  const port = Number(env.SM75_DSH_PORT);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error('SM75_DSH_PORT must be an integer in 1..65535');
  }
  const roleRaw = String(env.SM75_DSH_ROLE ?? 'user').trim().toLowerCase();
  const role = roleRaw === 'admin' ? 'admin' : 'user';
  const ownsHost = role === 'admin';
  const engineUrl = normalizeLoopbackEngineUrl(env.SM75_DSH_ENGINE_URL);
  const model = String(env.SM75_DSH_MODEL ?? '').trim();
  if (!model || /[\0\r\n]/.test(model)) {
    throw new Error('SM75_DSH_MODEL is required and must not contain control characters');
  }
  let contextWindow = null;
  if (env.SM75_DSH_CONTEXT_LEN !== undefined && String(env.SM75_DSH_CONTEXT_LEN).trim() !== '') {
    const parsedCtx = Number(env.SM75_DSH_CONTEXT_LEN);
    if (!Number.isSafeInteger(parsedCtx) || parsedCtx < 0) {
      throw new Error('SM75_DSH_CONTEXT_LEN must be a non-negative integer');
    }
    if (parsedCtx > 0) contextWindow = parsedCtx;
  }
  const allowImage = parseBool(env.SM75_DSH_ALLOW_IMAGE, false);
  const publicBase = normalizePublicBase(env.SM75_DSH_PUBLIC_BASE);
  // Strictly allow only "text" and "image" so DSH llm-pi-ai schema validation never fails.
  const input = filterDshInputModalities(null, allowImage);
  const arch = String(env.SM75_DSH_ARCH ?? '').trim();
  const thinking = deriveThinkingConfig(model, arch);
  const sessionSearchPath = path.join(homeDir, 'indexes', 'session-search.sqlite');
  const dshBase = env.SM75_DSH_BASE ? path.resolve(env.SM75_DSH_BASE) : DEFAULT_DSH_BASE;
  const readyTimeoutMsRaw = Number(env.SM75_DSH_READY_TIMEOUT_MS ?? DEFAULT_READY_TIMEOUT_MS);
  const readyTimeoutMs = Number.isFinite(readyTimeoutMsRaw) && readyTimeoutMsRaw >= 1000
    ? Math.floor(readyTimeoutMsRaw)
    : DEFAULT_READY_TIMEOUT_MS;

  const provider = {
    apiKeyEnv: 'SM75_ENGINE_KEY',
    api: 'openai-completions',
    thinkingBudgets: {low: 1024, medium: 4096, high: 16384},
    reasoning: thinking.reasoning,
    baseURL: engineUrl,
    compat: {supportsDeveloperRole: false, maxTokensField: 'max_tokens'},
    models: [
      {
        id: model,
        name: model,
        input,
        ...thinking.modelExtra,
        ...(contextWindow ? {contextWindow} : {}),
      },
    ],
  };
  const defaultModel = {
    provider: 'sm75-local',
    model,
    reasoningEffort: thinking.reasoning,
  };
  const settingsObj = {
    'llm-pi-ai': {
      providers: {
        'sm75-local': provider,
      },
    },
    'agent-default-model': defaultModel,
    'workspace-controller': {
      documentsDirectory: workspaceDir,
    },
    'session-query-sqlite': {
      path: sessionSearchPath,
      openAt: 'first-search',
    },
    'ui-brand-official': {
      disabled: true,
    },
    'ui-settings-general': {
      welcomeNoticeVersion: WELCOME_NOTICE_VERSION,
    },
    locale: {
      preference: 'zh',
    },
  };
  const patch = [
    {id: 'ui-brand-official', disabled: true},
    {id: 'ui-sidebar', disabled: true},
    {id: 'ui-plugin-manager', disabled: true},
    {id: 'system-prompt', config: {personaPrefix: PERSONA_PREFIX}},
    {id: 'workspace-controller', config: {documentsDirectory: workspaceDir}},
    {id: 'session-query-sqlite', config: {path: sessionSearchPath, openAt: 'first-search'}},
    {
      insert: [
        {
          id: 'sm75-workbench',
          name: 'sm75-workbench',
          config: {provider, defaultModel, role, ownsHost},
        },
        {id: 'sm75-brand', name: 'sm75-brand'},
        {id: 'dsh-watcher', name: 'dsh-watcher'},
        {id: 'sm75-workspace-tools', name: 'sm75-workspace-tools'},
      ],
    },
  ];
  return {
    homeDir,
    workspaceDir,
    indexesDir: path.join(homeDir, 'indexes'),
    settingsPath: path.join(homeDir, 'settings.yaml'),
    patchPath: path.join(homeDir, 'sm75-plugins.patch.json'),
    sessionSearchPath,
    port,
    role,
    ownsHost,
    engineUrl,
    model,
    arch,
    contextWindow,
    allowImage,
    publicBase,
    input,
    dshBase,
    readyTimeoutMs,
    provider,
    defaultModel,
    settingsObj,
    patch,
  };
}

function yamlScalar(value) {
  if (value === null) return 'null';
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) throw new Error('Non-finite number in YAML output');
    return String(value);
  }
  // JSON string quoting is valid YAML 1.2 and prevents injection from special characters.
  return JSON.stringify(String(value));
}

function toYaml(value, indent = 0) {
  const pad = ' '.repeat(indent);
  if (Array.isArray(value)) {
    if (value.length === 0) return '[]';
    const lines = [];
    for (const item of value) {
      if (item !== null && typeof item === 'object') {
        if (Array.isArray(item) && item.length === 0) {
          lines.push(`${pad}- []`);
        } else if (!Array.isArray(item) && Object.keys(item).length === 0) {
          lines.push(`${pad}- {}`);
        } else {
          const nested = toYaml(item, indent + 2);
          const nestedLines = nested.split('\n');
          const first = nestedLines[0].slice(indent + 2);
          lines.push(`${pad}- ${first}`);
          for (let i = 1; i < nestedLines.length; i++) lines.push(nestedLines[i]);
        }
      } else {
        lines.push(`${pad}- ${yamlScalar(item)}`);
      }
    }
    return lines.join('\n');
  }
  if (value !== null && typeof value === 'object') {
    const entries = Object.entries(value).filter(([, v]) => v !== undefined);
    if (entries.length === 0) return '{}';
    const lines = [];
    for (const [k, v] of entries) {
      const key = /^[A-Za-z0-9_-]+$/.test(k) ? k : JSON.stringify(k);
      if (v !== null && typeof v === 'object') {
        const isEmpty = Array.isArray(v) ? v.length === 0 : Object.keys(v).filter(ek => v[ek] !== undefined).length === 0;
        if (isEmpty) {
          lines.push(`${pad}${key}: ${Array.isArray(v) ? '[]' : '{}'}`);
        } else {
          lines.push(`${pad}${key}:`);
          lines.push(toYaml(v, indent + 2));
        }
      } else {
        lines.push(`${pad}${key}: ${yamlScalar(v)}`);
      }
    }
    return lines.join('\n');
  }
  return `${pad}${yamlScalar(value)}`;
}

function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function cloneSafeObject(obj) {
  if (!isPlainObject(obj)) return {};
  const out = {};
  for (const [k, v] of Object.entries(obj)) {
    if (k === '__proto__' || k === 'constructor' || k === 'prototype') continue;
    out[k] = v;
  }
  return out;
}

export function mergeSettingsObjects(existingObj, managedObj) {
  const base = cloneSafeObject(existingObj);
  const managed = cloneSafeObject(managedObj);

  const existingLlm = cloneSafeObject(base['llm-pi-ai']);
  const existingProviders = cloneSafeObject(existingLlm.providers);
  const managedLlm = cloneSafeObject(managed['llm-pi-ai']);
  const managedProviders = cloneSafeObject(managedLlm.providers);

  const existingWs = cloneSafeObject(base['workspace-controller']);
  const managedWs = cloneSafeObject(managed['workspace-controller']);

  const existingSearch = cloneSafeObject(base['session-query-sqlite']);
  const managedSearch = cloneSafeObject(managed['session-query-sqlite']);

  const existingBrand = cloneSafeObject(base['ui-brand-official']);
  const managedBrand = cloneSafeObject(managed['ui-brand-official']);

  const existingGeneral = cloneSafeObject(base['ui-settings-general']);
  const managedGeneral = cloneSafeObject(managed['ui-settings-general']);

  const existingLocale = cloneSafeObject(base.locale);
  const managedLocale = cloneSafeObject(managed.locale);
  const existingPref = typeof existingLocale.preference === 'string' ? existingLocale.preference.trim() : '';
  const resolvedLocalePref = existingPref === 'zh' || existingPref === 'en'
    ? existingPref
    : (managedLocale.preference === 'en' ? 'en' : 'zh');

  return {
    ...base,
    'llm-pi-ai': {
      ...existingLlm,
      ...managedLlm,
      providers: {
        ...existingProviders,
        ...managedProviders,
      },
    },
    'agent-default-model': managed['agent-default-model'],
    'workspace-controller': {
      ...existingWs,
      ...managedWs,
    },
    'session-query-sqlite': {
      ...existingSearch,
      ...managedSearch,
    },
    'ui-brand-official': {
      ...existingBrand,
      ...managedBrand,
    },
    'ui-settings-general': {
      ...existingGeneral,
      ...managedGeneral,
      welcomeNoticeVersion: WELCOME_NOTICE_VERSION,
    },
    locale: {
      ...managedLocale,
      ...existingLocale,
      preference: resolvedLocalePref,
    },
  };
}

async function loadYamlParser(dshBase) {
  const candidates = [];
  if (dshBase) {
    const distEntry = path.join(dshBase, 'yaml', 'dist', 'index.js');
    if (fs.existsSync(distEntry)) candidates.push(pathToFileURL(distEntry).href);
  }
  candidates.push('yaml');
  for (const spec of candidates) {
    try {
      const mod = await import(spec);
      const parse = mod?.parse ?? mod?.default?.parse;
      if (typeof parse === 'function') return parse;
    } catch {
      // Optional dependency; fall through cleanly.
    }
  }
  return null;
}

async function resolveEffectiveSettingsObj(cfg) {
  let existingRaw = '';
  try {
    const stat = fs.lstatSync(cfg.settingsPath);
    if (stat.isFile()) {
      existingRaw = fs.readFileSync(cfg.settingsPath, 'utf8');
    }
  } catch {
    return cfg.settingsObj;
  }
  if (!existingRaw.trim()) return cfg.settingsObj;
  const parseYaml = await loadYamlParser(cfg.dshBase);
  if (!parseYaml) return cfg.settingsObj;
  try {
    const parsed = parseYaml(existingRaw);
    if (isPlainObject(parsed)) {
      return mergeSettingsObjects(parsed, cfg.settingsObj);
    }
  } catch {
    // Corrupted or unparseable prior settings.yaml: regenerate cleanly with managed defaults.
  }
  return cfg.settingsObj;
}

export function renderSettingsYaml(cfg) {
  return `${toYaml(cfg.settingsObj, 0)}\n`;
}

export function renderPatchJson(cfg) {
  return `${JSON.stringify(cfg.patch, null, 2)}\n`;
}

export function parseReadyToken(text) {
  if (typeof text !== 'string' || !text) return null;
  let match;
  let last = null;
  TOKEN_RE.lastIndex = 0;
  while ((match = TOKEN_RE.exec(text)) !== null) {
    last = match[1];
  }
  return last;
}

export function redactSecrets(text, secrets = []) {
  let out = String(text ?? '');
  out = out.replace(/([?&]token=)[A-Za-z0-9_-]+/g, '$1[REDACTED]');
  for (const secret of secrets) {
    if (typeof secret === 'string' && secret.length >= 4) {
      out = out.split(secret).join('[REDACTED]');
    }
  }
  return out;
}

function resolvePrivilegeDrop(env = process.env) {
  if (process.platform === 'win32' || typeof process.getuid !== 'function' || process.getuid() !== 0) {
    return null;
  }
  if (String(env.SM75_DSH_DROP_PRIVS ?? '1') === '0') return null;
  const uid = Number(env.SM75_DSH_UID ?? 1000);
  const gid = Number(env.SM75_DSH_GID ?? 1000);
  if (!Number.isInteger(uid) || uid < 1 || !Number.isInteger(gid) || gid < 1) {
    throw new Error('SM75_DSH_UID and SM75_DSH_GID must be positive integers');
  }
  return {uid, gid};
}

function ensureDirectories(cfg, dropPrivs) {
  const homeParent = path.dirname(cfg.homeDir);
  const workParent = path.dirname(cfg.workspaceDir);
  fs.mkdirSync(homeParent, {recursive: true, mode: 0o755});
  fs.mkdirSync(workParent, {recursive: true, mode: 0o755});
  for (const dir of [cfg.homeDir, cfg.indexesDir, cfg.workspaceDir]) {
    fs.mkdirSync(dir, {recursive: true, mode: 0o700});
    if (process.platform !== 'win32') {
      try { fs.chmodSync(dir, 0o700); } catch {}
      if (dropPrivs) fs.chownSync(dir, dropPrivs.uid, dropPrivs.gid);
    }
  }
}

function writeAtomicFile(targetPath, content, dropPrivs) {
  let existing;
  try {
    existing = fs.lstatSync(targetPath);
  } catch (err) {
    if (err.code !== 'ENOENT') throw err;
  }
  if (existing) {
    if (!existing.isFile()) {
      throw new Error(`Refusing to overwrite non-regular file: ${targetPath}`);
    }
    try {
      const current = fs.readFileSync(targetPath, 'utf8');
      if (current === content) {
        if (dropPrivs && process.platform !== 'win32'
          && (existing.uid !== dropPrivs.uid || existing.gid !== dropPrivs.gid)) {
          fs.chownSync(targetPath, dropPrivs.uid, dropPrivs.gid);
        }
        return false;
      }
    } catch {
      // Fall through and rewrite atomically if unreadable.
    }
  }
  const tmpPath = path.join(path.dirname(targetPath), `.sm75-tmp-${crypto.randomUUID()}`);
  const flags = fs.constants.O_WRONLY | fs.constants.O_CREAT | fs.constants.O_EXCL | (fs.constants.O_NOFOLLOW ?? 0);
  const fd = fs.openSync(tmpPath, flags, 0o600);
  try {
    fs.writeFileSync(fd, content, 'utf8');
    if (dropPrivs && process.platform !== 'win32') {
      fs.fchownSync(fd, dropPrivs.uid, dropPrivs.gid);
    }
  } finally {
    fs.closeSync(fd);
  }
  try {
    fs.renameSync(tmpPath, targetPath);
  } catch (err) {
    try { fs.unlinkSync(tmpPath); } catch {}
    throw err;
  }
  return true;
}

async function run() {
  const dryRun = process.argv.includes('--dry-run');
  const cfg = buildWorkerConfig(process.env);
  const dropPrivs = dryRun ? null : resolvePrivilegeDrop(process.env);
  const effectiveSettingsObj = await resolveEffectiveSettingsObj(cfg);
  const settingsYaml = renderSettingsYaml({...cfg, settingsObj: effectiveSettingsObj});
  const patchJson = renderPatchJson(cfg);
  const binJs = path.join(cfg.dshBase, '@deepseek-ai', 'dsh', 'lib', 'bin.js');
  const dshCliFlags = [
    '--profile', 'web',
    '--patch', cfg.patchPath,
    '--no-open',
    '--host', '127.0.0.1',
    '--port', String(cfg.port),
  ];
  const dshArgs = [binJs, ...dshCliFlags];

  ensureDirectories(cfg, dropPrivs);
  writeAtomicFile(cfg.settingsPath, settingsYaml, dropPrivs);
  writeAtomicFile(cfg.patchPath, patchJson, dropPrivs);

  if (dryRun) {
    process.stdout.write(JSON.stringify({
      dryRun: true,
      harnessVersion: HARNESS_VERSION,
      role: cfg.role,
      ownsHost: cfg.ownsHost,
      port: cfg.port,
      homeDir: cfg.homeDir,
      workspaceDir: cfg.workspaceDir,
      settingsPath: cfg.settingsPath,
      patchPath: cfg.patchPath,
      sessionSearchPath: cfg.sessionSearchPath,
      engineUrl: cfg.engineUrl,
      model: cfg.model,
      contextWindow: cfg.contextWindow,
      publicBase: cfg.publicBase || null,
      input: cfg.input,
      args: dshArgs,
    }) + '\n');
    return;
  }

  if (!fs.existsSync(binJs)) {
    throw new Error(`DSH binary entrypoint not found: ${binJs}`);
  }
  const apiKey = String(process.env.SM75_DSH_API_KEY ?? '');
  const controlKey = String(process.env.SM75_WORKBENCH_CONTROL_KEY || crypto.randomBytes(24).toString('base64url'));
  const childEnv = {
    DSH_HOME: cfg.homeDir,
    HOME: cfg.workspaceDir,
    DSH_TELEMETRY_DISABLED: '1',
    OTEL_SDK_DISABLED: '1',
    NO_UPDATE_NOTIFIER: '1',
    npm_config_update_notifier: 'false',
    npm_config_offline: 'true',
    DO_NOT_TRACK: '1',
    NODE_COMPILE_CACHE_READONLY: '1',
    SM75_ENGINE_KEY: apiKey,
    SM75_WORKBENCH_CONTROL_KEY: controlKey,
    SM75_DSH_ROLE: cfg.role,
    SM75_DSH_ENGINE_URL: cfg.engineUrl,
    ...(cfg.arch ? {SM75_DSH_ARCH: cfg.arch} : {}),
    ...(cfg.publicBase ? {SM75_DSH_PUBLIC_BASE: cfg.publicBase} : {}),
    CUDA_VISIBLE_DEVICES: '',
  };
  for (const name of ['PATH', 'LANG', 'LC_ALL', 'TZ', 'NODE_EXTRA_CA_CERTS', 'NODE_COMPILE_CACHE']) {
    if (process.env[name] !== undefined) childEnv[name] = process.env[name];
  }

  if (dropPrivs && process.platform !== 'win32') {
    if (typeof process.setgroups === 'function') {
      process.setgroups([dropPrivs.gid]);
    }
    process.setgid(dropPrivs.gid);
    process.setuid(dropPrivs.uid);
  }

  process.chdir(cfg.workspaceDir);
  for (const key of Object.keys(process.env)) {
    if (!Object.prototype.hasOwnProperty.call(childEnv, key)) {
      delete process.env[key];
    }
  }
  Object.assign(process.env, childEnv);
  process.argv = [process.execPath, binJs, ...dshCliFlags];

  let shuttingDown = false;
  const onSignal = sig => {
    if (shuttingDown) return;
    shuttingDown = true;
    // Allow DSH's own SIGTERM/SIGINT listeners to shut down cleanly; exit promptly if none or hung.
    if (process.listenerCount(sig) <= 1) {
      process.exit(0);
    }
    const timer = setTimeout(() => process.exit(0), 4000);
    timer.unref?.();
  };
  process.on('SIGTERM', () => onSignal('SIGTERM'));
  process.on('SIGINT', () => onSignal('SIGINT'));

  // Launch DSH directly in-process via its exported embedded CLI entrypoint, collapsing
  // the double Node 24 VM spawn and 200ms babysitter poll.
  const dshMod = await import(pathToFileURL(binJs).href);
  if (typeof dshMod.runCli === 'function') {
    await dshMod.runCli();
  }
}

function isMainModule() {
  if (!process.argv[1]) return false;
  try {
    return fs.realpathSync(process.argv[1]) === fileURLToPath(import.meta.url);
  } catch {
    return path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
  }
}

if (isMainModule()) {
  run().catch(err => {
    const safe = redactSecrets(err?.message || String(err), [
      process.env.SM75_DSH_API_KEY,
      process.env.SM75_WORKBENCH_CONTROL_KEY,
    ]);
    process.stderr.write(`[dsh-worker] ${safe}\n`);
    process.exit(1);
  });
}
