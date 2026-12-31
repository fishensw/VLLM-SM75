import {setManagedModel} from './managed-model.js';
import {timingSafeEqual} from 'node:crypto';

export const HARNESS_VERSION = '0.4.0-rc.2';
const ALLOWED_DSH_MODALITIES = new Set(['text', 'image']);
const DEFAULT_ENGINE_BASE_URL = 'http://127.0.0.1:8000/v1';
const DEFAULT_PROVIDER_COMPAT = Object.freeze({supportsDeveloperRole: false, maxTokensField: 'max_tokens'});
const DEFAULT_THINKING_BUDGETS = Object.freeze({low: 1024, medium: 4096, high: 16384});
const MAX_CONTROL_BODY_BYTES = 256 * 1024;
const SAFE_MCP_ID_RE = /^[A-Za-z0-9._-]{1,64}$/;
const SAFE_PLUGIN_ID_RE = /^[A-Za-z0-9@._/-]{1,128}$/;
const SAFE_SESSION_ID_RE = /^[A-Za-z0-9._-]{1,128}$/;
const SAFE_TOOL_LOADING_RE = /^[A-Za-z0-9_-]{1,32}$/;
const FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype']);
const PROTECTED_PLUGIN_IDS = new Set(['sm75-workbench']);
const INTERNAL_CORDIS_PLUGIN_RE = /^(?:llm-|agent-|session-|auxiliary-|workspace-|ui-|system-prompt|sm75-|dsh-client-|dsh-core-|dsh-host-|dsh-api-|dsh-session|dsh-workspace|cordis-|mcp-manager|mcp-account|web-|webserver|modules|connection|shortcuts|locale|resources|file-|directory-picker|settings-|script-realm|authentication-|plugin-inventory|shared-texture|open-in-app|message-feedback|harness-|entry-customization|client-|tool-|compaction-|plan-mode|command-|typert-)/i;
const CJK_RE = /[\u4e00-\u9fff]/;
const KNOWN_BUNDLE_ZH_META = Object.freeze({
  '@deepseek-ai/dsh-browser-bundle': {
    name: '浏览器自动化',
    description: '提供网页浏览、页面交互与截图采集能力',
  },
  '@deepseek-ai/dsh-web-search-bundle': {
    name: '联网搜索',
    description: '提供实时网页检索与内容抓取能力',
  },
  '@deepseek-ai/dsh-search-bundle': {
    name: '联网搜索',
    description: '提供实时网页检索与内容抓取能力',
  },
  '@deepseek-ai/dsh-office-bundle': {
    name: '办公文档套件',
    description: '支持 Word、Excel、PPT 与 PDF 文档的解析与生成',
  },
  '@deepseek-ai/dsh-document-bundle': {
    name: '文档处理套件',
    description: '提供 PDF 与结构化文档解析、转换与导出能力',
  },
  '@deepseek-ai/dsh-python-bundle': {
    name: 'Python 运行环境',
    description: '提供本地 Python 脚本执行与数据分析能力',
  },
  '@deepseek-ai/dsh-git-bundle': {
    name: 'Git 版本管理',
    description: '提供代码仓库状态检查、提交与差异分析工具',
  },
  '@deepseek-ai/dsh-github-bundle': {
    name: 'GitHub 集成',
    description: '提供 GitHub 仓库、Issue 与 Pull Request 协作能力',
  },
  '@deepseek-ai/dsh-memory-bundle': {
    name: '长期记忆',
    description: '跨会话保存与检索工作区偏好及上下文知识',
  },
  '@deepseek-ai/dsh-scheduler-bundle': {
    name: '定时任务调度',
    description: '支持在工作区内安排定期或延迟执行的智能体任务',
  },
  '@deepseek-ai/dsh-cron-bundle': {
    name: '定时任务调度',
    description: '支持在工作区内安排定期或延迟执行的智能体任务',
  },
  '@deepseek-ai/dsh-mcp-bundle': {
    name: 'MCP 扩展套件',
    description: '提供模型上下文协议工具集成与连接管理',
  },
  '@deepseek-ai/dsh-connectors-bundle': {
    name: '外部连接器',
    description: '连接第三方数据源与协作服务',
  },
  '@deepseek-ai/dsh-image-bundle': {
    name: '图像处理',
    description: '提供图片解析、标注与编辑能力',
  },
  '@deepseek-ai/dsh-media-bundle': {
    name: '多媒体处理',
    description: '提供图像、音频与视频文件解析与处理能力',
  },
  '@deepseek-ai/dsh-computer-use-bundle': {
    name: '桌面操控',
    description: '提供图形界面操作与自动化交互能力',
  },
  '@deepseek-ai/dsh-code-bundle': {
    name: '代码工程增强',
    description: '提供代码检索、重构与工程辅助工具',
  },
  '@deepseek-ai/dsh-research-bundle': {
    name: '深度研究',
    description: '支持多轮检索、资料汇总与结构化研究报告生成',
  },
  '@deepseek-ai/dsh-feishu-bundle': {
    name: '飞书集成',
    description: '连接飞书文档、消息与团队协作工作流',
  },
  '@deepseek-ai/dsh-slack-bundle': {
    name: 'Slack 集成',
    description: '连接 Slack 频道消息与工作区通知',
  },
  '@deepseek-ai/dsh-notion-bundle': {
    name: 'Notion 集成',
    description: '读写与检索 Notion 页面和数据库',
  },
  '@deepseek-ai/dsh-terminal-bundle': {
    name: '终端工具增强',
    description: '提供增强型终端命令执行与进程管理能力',
  },
});

export function isInternalCordisPluginId(id) {
  if (typeof id !== 'string') return true;
  const trimmed = id.trim();
  if (!trimmed) return true;
  const unscoped = trimmed.replace(/^@[^/]+\//, '');
  return INTERNAL_CORDIS_PLUGIN_RE.test(trimmed) || INTERNAL_CORDIS_PLUGIN_RE.test(unscoped);
}

function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function isSafeObjectKey(key) {
  return (
    typeof key === 'string' &&
    key.length > 0 &&
    key.length <= 256 &&
    !FORBIDDEN_KEYS.has(key) &&
    !/[\0\r\n]/.test(key)
  );
}

function isValidSafeMcpId(id) {
  return (
    typeof id === 'string' &&
    SAFE_MCP_ID_RE.test(id) &&
    id !== '.' &&
    id !== '..' &&
    !FORBIDDEN_KEYS.has(id)
  );
}

function redactMessage(raw, extraSecrets = []) {
  let out = String(raw ?? '');
  const secrets = [
    process.env.SM75_ENGINE_KEY,
    process.env.SM75_WORKBENCH_CONTROL_KEY,
    ...extraSecrets,
  ];
  for (const s of secrets) {
    if (typeof s === 'string' && s.length >= 4) {
      out = out.split(s).join('[REDACTED]');
    }
  }
  return out
    .replace(/Bearer\s+\S+/gi, 'Bearer [REDACTED]')
    .replace(/([?&]token=)[A-Za-z0-9_-]+/g, '$1[REDACTED]')
    .slice(0, 400);
}

// Unified thinking configuration aligned with DSH 0.4.0-rc.2 llm-pi-ai & agent-default-model schemas.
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

// DSH llm-pi-ai schema accepts only "text" and "image" (never "video"),
// never accepts obsolete model.reasoning / model.defaultReasoningEffort,
// and requires model.reasoningEfforts + provider.reasoning for thinking controls.
export function sanitizeProviderForDsh(provider, archHint = '') {
  if (!isPlainObject(provider)) return provider;
  if (!Array.isArray(provider.models)) return {...provider};
  let primaryThinking = null;
  const models = provider.models.map((model, idx) => {
    if (!isPlainObject(model)) return model;
    const {
      reasoning: _dropReasoning,
      defaultReasoningEffort: _dropDefaultReasoningEffort,
      ...rest
    } = model;
    const filtered = Array.isArray(rest.input)
      ? [...new Set(rest.input.filter(item => ALLOWED_DSH_MODALITIES.has(item)))]
      : ['text'];
    const derived = deriveThinkingConfig(String(rest.id ?? ''), archHint);
    if (idx === 0) primaryThinking = derived;

    const hasEfforts = isPlainObject(rest.reasoningEfforts) && Object.keys(rest.reasoningEfforts).length > 0;
    const reasoningEfforts = hasEfforts ? rest.reasoningEfforts : derived.modelExtra.reasoningEfforts;
    const compat = isPlainObject(rest.compat) && typeof rest.compat.thinkingFormat === 'string' && rest.compat.thinkingFormat
      ? rest.compat
      : derived.modelExtra.compat;
    const name = (typeof rest.name === 'string' && rest.name.trim()) ? rest.name.trim() : String(rest.id ?? '');

    return {
      ...rest,
      name,
      input: filtered.length ? filtered : ['text'],
      reasoningEfforts,
      compat,
    };
  });

  const fallbackThinking = primaryThinking || deriveThinkingConfig('', archHint);
  const providerReasoning = typeof provider.reasoning === 'string' && provider.reasoning.trim()
    ? provider.reasoning.trim()
    : fallbackThinking.reasoning;
  const thinkingBudgets = isPlainObject(provider.thinkingBudgets) && Object.keys(provider.thinkingBudgets).length > 0
    ? provider.thinkingBudgets
    : {...DEFAULT_THINKING_BUDGETS};
  const providerCompat = {
    ...DEFAULT_PROVIDER_COMPAT,
    ...(isPlainObject(provider.compat) ? provider.compat : {}),
  };

  return {
    ...provider,
    apiKeyEnv: provider.apiKeyEnv || 'SM75_ENGINE_KEY',
    api: provider.api || 'openai-completions',
    reasoning: providerReasoning,
    thinkingBudgets,
    compat: providerCompat,
    models,
  };
}

// Host ownership is strictly gated to role === 'admin' (fails closed).
export function resolveOwnsHost(config = {}, env = process.env) {
  const role = String(config?.role ?? env?.SM75_DSH_ROLE ?? 'user').trim().toLowerCase();
  return config?.ownsHost === true && role === 'admin';
}

export function normalizeLoopbackV1Url(raw) {
  if (typeof raw !== 'string' || !raw.trim()) return null;
  let parsed;
  try { parsed = new URL(raw.trim()); } catch { return null; }
  if (parsed.protocol !== 'http:' || parsed.hostname !== '127.0.0.1') return null;
  if (parsed.search || parsed.hash || parsed.username || parsed.password) return null;
  const portNum = parsed.port ? Number(parsed.port) : 80;
  if (!Number.isInteger(portNum) || portNum < 1 || portNum > 65535) return null;
  const cleanPath = parsed.pathname.replace(/\/+$/, '');
  const finalPath = cleanPath === '' ? '/v1' : cleanPath;
  if (finalPath !== '/v1' && finalPath !== '/internal/dsh-v1') return null;
  return `http://127.0.0.1:${portNum}${finalPath}`;
}

export function normalizeModelUpdatePayload(next, currentConfig = {}, allowedBaseUrls) {
  if (!isPlainObject(next)) {
    throw Error('无效的模型配置');
  }
  const normalizedAllowed = new Set();
  if (allowedBaseUrls instanceof Set) {
    for (const candidate of allowedBaseUrls) {
      const normalized = normalizeLoopbackV1Url(candidate);
      if (normalized) normalizedAllowed.add(normalized);
    }
  } else {
    normalizedAllowed.add(DEFAULT_ENGINE_BASE_URL);
    const cfgUrl = normalizeLoopbackV1Url(currentConfig?.provider?.baseURL);
    const envUrl = normalizeLoopbackV1Url(process.env.SM75_DSH_ENGINE_URL);
    if (cfgUrl) normalizedAllowed.add(cfgUrl);
    if (envUrl) normalizedAllowed.add(envUrl);
  }
  const isAllowed = candidate => {
    const normalized = normalizeLoopbackV1Url(candidate);
    return normalized !== null && normalizedAllowed.has(normalized);
  };
  const archHint = String(next.arch ?? next.archHint ?? currentConfig?.arch ?? process.env.SM75_DSH_ARCH ?? '').trim();
  let nextProvider;
  let nextDefaultModel;
  if (next.provider && next.defaultModel) {
    const nextBaseUrl = normalizeLoopbackV1Url(next.provider?.baseURL);
    const modelId = typeof next.defaultModel?.model === 'string' ? next.defaultModel.model.trim() : '';
    if (
      next.defaultModel?.provider !== 'sm75-local' ||
      !modelId ||
      modelId.length > 256 ||
      /[\0\r\n]/.test(modelId) ||
      !nextBaseUrl ||
      !isAllowed(nextBaseUrl) ||
      next.provider?.apiKeyEnv !== 'SM75_ENGINE_KEY'
    ) {
      throw Error('无效的本地模型连接');
    }
    nextProvider = sanitizeProviderForDsh({...next.provider, baseURL: nextBaseUrl}, archHint);
    const derived = deriveThinkingConfig(modelId, archHint);
    const reasoningEffort = typeof next.defaultModel.reasoningEffort === 'string' && next.defaultModel.reasoningEffort.trim()
      ? next.defaultModel.reasoningEffort.trim()
      : (nextProvider.reasoning || derived.reasoning);
    nextDefaultModel = {
      provider: 'sm75-local',
      model: modelId,
      reasoningEffort,
    };
  } else if (typeof next.model === 'string' && next.model.trim()) {
    const modelId = next.model.trim();
    if (modelId.length > 256 || /[\0\r\n]/.test(modelId)) {
      throw Error('无效的模型标识');
    }
    const candidateUrl = next.engineUrl ?? currentConfig.provider?.baseURL ?? DEFAULT_ENGINE_BASE_URL;
    const nextBaseUrl = normalizeLoopbackV1Url(candidateUrl);
    if (!nextBaseUrl || !isAllowed(nextBaseUrl)) {
      throw Error('无效的本地模型连接');
    }
    const baseProvider = isPlainObject(currentConfig.provider)
      ? currentConfig.provider
      : {
          apiKeyEnv: 'SM75_ENGINE_KEY',
          api: 'openai-completions',
          compat: {...DEFAULT_PROVIDER_COMPAT},
          thinkingBudgets: {...DEFAULT_THINKING_BUDGETS},
        };
    const prevModel = Array.isArray(baseProvider.models) && isPlainObject(baseProvider.models[0])
      ? baseProvider.models[0]
      : {input: ['text']};
    const thinking = deriveThinkingConfig(modelId, archHint);
    const nextModel = {
      id: modelId,
      name: modelId,
      input: Array.isArray(next.input) ? next.input : prevModel.input,
      ...thinking.modelExtra,
      ...(Number.isSafeInteger(next.contextWindow) && next.contextWindow > 0
        ? {contextWindow: next.contextWindow}
        : (Number.isSafeInteger(prevModel.contextWindow) && prevModel.contextWindow > 0
          ? {contextWindow: prevModel.contextWindow}
          : {})),
      ...(Number.isSafeInteger(next.maxTokens) && next.maxTokens > 0
        ? {maxTokens: next.maxTokens}
        : (Number.isSafeInteger(prevModel.maxTokens) && prevModel.maxTokens > 0
          ? {maxTokens: prevModel.maxTokens}
          : {})),
    };
    nextProvider = sanitizeProviderForDsh({
      ...baseProvider,
      apiKeyEnv: 'SM75_ENGINE_KEY',
      api: baseProvider.api || 'openai-completions',
      baseURL: nextBaseUrl,
      reasoning: thinking.reasoning,
      thinkingBudgets: {...DEFAULT_THINKING_BUDGETS},
      compat: {...DEFAULT_PROVIDER_COMPAT},
      models: [nextModel],
    }, archHint);
    nextDefaultModel = {
      provider: 'sm75-local',
      model: modelId,
      reasoningEffort: thinking.reasoning,
    };
  } else {
    throw Error('无效的本地模型连接');
  }
  if (next.engineKey !== undefined && (typeof next.engineKey !== 'string' || !next.engineKey || next.engineKey.length > 4096)) {
    throw Error('无效凭据');
  }
  return {provider: nextProvider, defaultModel: nextDefaultModel, engineKey: next.engineKey};
}

function getSettingsSectionValue(ctx, ns) {
  try {
    const rows = ctx.settings?.describe?.();
    if (!Array.isArray(rows)) return undefined;
    const row = rows.find(item => item && item.ns === ns);
    return row?.value;
  } catch {
    return undefined;
  }
}

function stableJsonEqual(a, b) {
  const normalize = val => {
    if (val === null || typeof val !== 'object') return val;
    if (Array.isArray(val)) return val.map(normalize);
    const out = {};
    for (const k of Object.keys(val).sort()) {
      if (val[k] !== undefined) out[k] = normalize(val[k]);
    }
    return out;
  };
  try {
    return JSON.stringify(normalize(a)) === JSON.stringify(normalize(b));
  } catch {
    return false;
  }
}

async function readJsonBody(req, maxBytes = MAX_CONTROL_BODY_BYTES) {
  const chunks = [];
  let total = 0;
  for await (const chunk of req) {
    const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    total += buf.length;
    if (total > maxBytes) {
      const err = new Error('请求体过大');
      err.statusCode = 413;
      throw err;
    }
    chunks.push(buf);
  }
  const text = Buffer.concat(chunks).toString('utf8').trim();
  if (!text) return {};
  try {
    return JSON.parse(text);
  } catch {
    const err = new Error('无效的 JSON 请求体');
    err.statusCode = 400;
    throw err;
  }
}

function collectLiveToolNames(ctx) {
  try {
    const svc = typeof ctx.get === 'function' ? ctx.get('tools') : null;
    if (!svc) return [];
    let raw = [];
    if (typeof svc.list === 'function') {
      raw = svc.list();
    } else if (typeof svc.snapshot === 'function') {
      const snap = svc.snapshot();
      raw = Array.isArray(snap) ? snap : (Array.isArray(snap?.tools) ? snap.tools : []);
    } else if (typeof svc.getAll === 'function') {
      raw = svc.getAll();
    } else if (svc instanceof Map) {
      raw = [...svc.keys()];
    } else if (Array.isArray(svc)) {
      raw = svc;
    } else if (typeof svc[Symbol.iterator] === 'function') {
      raw = [...svc];
    }
    if (!Array.isArray(raw)) return [];
    return raw
      .map(item => (typeof item === 'string' ? item : String(item?.name ?? item?.id ?? '')))
      .filter(Boolean);
  } catch {
    return [];
  }
}

function redactMcpServer(id, entry, liveToolNames = []) {
  const safeEntry = isPlainObject(entry) ? entry : {};
  const transport = safeEntry.transport === 'streamable-http' ? 'streamable-http' : 'stdio';
  const envKeys = isPlainObject(safeEntry.env)
    ? Object.keys(safeEntry.env).filter(isSafeObjectKey).sort()
    : [];
  const envRedacted = {};
  for (const key of envKeys) envRedacted[key] = '***';

  const headerKeys = isPlainObject(safeEntry.headers)
    ? Object.keys(safeEntry.headers).filter(isSafeObjectKey).sort()
    : [];
  const headersRedacted = {};
  for (const key of headerKeys) headersRedacted[key] = '***';

  const prefix = `mcp__${id}__`;
  const tools = liveToolNames.filter(name => name.startsWith(prefix)).slice(0, 200);

  const out = {
    id,
    transport,
    enabled: safeEntry.enabled !== false,
    ...(typeof safeEntry.toolLoading === 'string' && safeEntry.toolLoading.trim()
      ? {toolLoading: safeEntry.toolLoading.trim()}
      : {}),
    envKeys,
    envRedacted,
    headerKeys,
    headersRedacted,
    toolCount: tools.length,
    tools,
  };
  if (transport === 'stdio') {
    out.command = typeof safeEntry.command === 'string' ? safeEntry.command : '';
    out.args = Array.isArray(safeEntry.args) ? safeEntry.args.map(String) : [];
    if (typeof safeEntry.cwd === 'string' && safeEntry.cwd) out.cwd = safeEntry.cwd;
  } else {
    out.url = typeof safeEntry.url === 'string' ? safeEntry.url : '';
  }
  return out;
}

function mergeSecretMap(incoming, existing, removeKeys) {
  const prev = isPlainObject(existing) ? existing : {};
  const toRemove = new Set(Array.isArray(removeKeys) ? removeKeys.map(String) : []);
  const out = {};
  for (const [key, val] of Object.entries(prev)) {
    if (!isSafeObjectKey(key) || toRemove.has(key)) continue;
    if (typeof val === 'string') out[key] = val;
  }
  if (incoming !== undefined && !isPlainObject(incoming)) {
    const err = new Error('env/headers 必须为键值对象');
    err.statusCode = 400;
    throw err;
  }
  if (isPlainObject(incoming)) {
    for (const [key, val] of Object.entries(incoming)) {
      if (!isSafeObjectKey(key)) {
        const err = new Error('env/headers 包含非法键名');
        err.statusCode = 400;
        throw err;
      }
      if (val === null) {
        delete out[key];
        continue;
      }
      if (typeof val !== 'string' || val.length > 8192 || /\0/.test(val)) {
        const err = new Error('env/headers 包含非法值');
        err.statusCode = 400;
        throw err;
      }
      if (val === '***') {
        // Preserve existing secret value when UI sends masked placeholder.
        continue;
      }
      out[key] = val;
    }
  }
  return Object.keys(out).length ? out : undefined;
}

function validateAndBuildMcpEntry(body, existingEntry) {
  if (!isPlainObject(body)) {
    const err = new Error('无效的 MCP 配置请求体');
    err.statusCode = 400;
    throw err;
  }
  const id = typeof body.id === 'string' ? body.id.trim() : '';
  if (!isValidSafeMcpId(id)) {
    const err = new Error('无效的 MCP 服务器标识');
    err.statusCode = 400;
    throw err;
  }
  const transport = typeof body.transport === 'string' ? body.transport.trim() : '';
  if (transport !== 'stdio' && transport !== 'streamable-http') {
    const err = new Error('无效的 MCP 传输类型，仅支持 stdio 或 streamable-http');
    err.statusCode = 400;
    throw err;
  }

  const enabled = body.enabled === undefined
    ? (isPlainObject(existingEntry) ? existingEntry.enabled !== false : true)
    : Boolean(body.enabled);

  let toolLoading;
  if (body.toolLoading !== undefined && body.toolLoading !== null && String(body.toolLoading).trim() !== '') {
    const tl = String(body.toolLoading).trim();
    if (!SAFE_TOOL_LOADING_RE.test(tl)) {
      const err = new Error('无效的 toolLoading 选项');
      err.statusCode = 400;
      throw err;
    }
    toolLoading = tl;
  } else if (body.toolLoading === undefined && isPlainObject(existingEntry) && typeof existingEntry.toolLoading === 'string' && existingEntry.toolLoading.trim()) {
    toolLoading = existingEntry.toolLoading.trim();
  }

  const entry = {
    transport,
    enabled,
    ...(toolLoading ? {toolLoading} : {}),
  };

  if (transport === 'stdio') {
    const command = typeof body.command === 'string' ? body.command.trim() : '';
    if (!command || command.length > 1024 || /[\0\r\n]/.test(command)) {
      const err = new Error('stdio 模式必须提供有效的 command');
      err.statusCode = 400;
      throw err;
    }
    let args = [];
    if (body.args !== undefined) {
      if (!Array.isArray(body.args) || body.args.length > 128) {
        const err = new Error('args 必须为字符串数组（最多 128 项）');
        err.statusCode = 400;
        throw err;
      }
      for (const item of body.args) {
        if (typeof item !== 'string' || item.length > 4096 || /\0/.test(item)) {
          const err = new Error('args 包含非法参数项');
          err.statusCode = 400;
          throw err;
        }
        args.push(item);
      }
    }
    let cwd;
    if (body.cwd !== undefined && body.cwd !== null && String(body.cwd).trim() !== '') {
      const rawCwd = String(body.cwd).trim();
      if (rawCwd.length > 1024 || /[\0\r\n]/.test(rawCwd)) {
        const err = new Error('cwd 包含非法字符');
        err.statusCode = 400;
        throw err;
      }
      cwd = rawCwd;
    }
    const env = mergeSecretMap(body.env, existingEntry?.env, body.removeEnvKeys);
    entry.command = command;
    entry.args = args;
    if (cwd) entry.cwd = cwd;
    if (env) entry.env = env;
  } else {
    const rawUrl = typeof body.url === 'string' ? body.url.trim() : '';
    if (!rawUrl || rawUrl.length > 2048 || /[\0\r\n]/.test(rawUrl)) {
      const err = new Error('streamable-http 模式必须提供有效的 URL');
      err.statusCode = 400;
      throw err;
    }
    let parsedUrl;
    try {
      parsedUrl = new URL(rawUrl);
    } catch {
      const err = new Error('streamable-http URL 格式无效');
      err.statusCode = 400;
      throw err;
    }
    if (parsedUrl.protocol !== 'http:' && parsedUrl.protocol !== 'https:') {
      const err = new Error('streamable-http URL 仅支持 http/https 协议');
      err.statusCode = 400;
      throw err;
    }
    const headers = mergeSecretMap(body.headers, existingEntry?.headers, body.removeHeaderKeys);
    entry.url = rawUrl;
    if (headers) entry.headers = headers;
  }

  return {id, entry};
}

function pickAnyTextField(value) {
  if (typeof value === 'string') return value.trim();
  if (isPlainObject(value)) {
    for (const key of ['zh', 'zh-CN', 'zh-Hans', 'en']) {
      if (typeof value[key] === 'string' && value[key].trim()) {
        return value[key].trim();
      }
    }
  }
  return '';
}

function pickZhObjectField(value) {
  if (isPlainObject(value)) {
    for (const key of ['zh', 'zh-CN', 'zh-Hans']) {
      if (typeof value[key] === 'string' && value[key].trim()) {
        return value[key].trim();
      }
    }
  }
  return '';
}

function lookupKnownBundleZhMeta(bundleName) {
  if (!bundleName) return null;
  if (Object.prototype.hasOwnProperty.call(KNOWN_BUNDLE_ZH_META, bundleName)) {
    return KNOWN_BUNDLE_ZH_META[bundleName];
  }
  const scoped = bundleName.startsWith('@') ? bundleName : `@deepseek-ai/${bundleName}`;
  if (Object.prototype.hasOwnProperty.call(KNOWN_BUNDLE_ZH_META, scoped)) {
    return KNOWN_BUNDLE_ZH_META[scoped];
  }
  return null;
}

function mapBundleItem(bundle, fallbackSource = 'installed') {
  const idField = typeof bundle.id === 'string' ? bundle.id.trim() : '';
  const nameField = typeof bundle.name === 'string' ? bundle.name.trim() : '';
  const pkgField = typeof bundle.packageName === 'string' ? bundle.packageName.trim() : '';
  const bundleName = idField || pkgField || nameField;
  if (!bundleName) return null;

  const knownZh = lookupKnownBundleZhMeta(bundleName);
  const rawLocalizedName = pickAnyTextField(bundle.localizedName);
  const rawDisplayName =
    rawLocalizedName
    || pickAnyTextField(bundle.displayName)
    || pickAnyTextField(bundle.title)
    || pickAnyTextField(bundle.label)
    || (nameField && nameField !== bundleName ? nameField : '');
  const upstreamZhName =
    pickAnyTextField(bundle.i18n?.zh?.name ?? bundle.i18n?.['zh-CN']?.name ?? bundle.locales?.zh?.name)
    || pickZhObjectField(bundle.localizedName)
    || pickZhObjectField(bundle.displayName)
    || (CJK_RE.test(rawLocalizedName) ? rawLocalizedName : '')
    || (CJK_RE.test(rawDisplayName) ? rawDisplayName : '');
  const localizedName = upstreamZhName || knownZh?.name || '';

  const rawLocalizedDesc = pickAnyTextField(bundle.localizedDesc ?? bundle.localizedDescription);
  const rawDesc =
    rawLocalizedDesc
    || pickAnyTextField(bundle.description)
    || pickAnyTextField(bundle.summary);
  const upstreamZhDesc =
    pickAnyTextField(bundle.i18n?.zh?.description ?? bundle.i18n?.['zh-CN']?.description ?? bundle.locales?.zh?.description)
    || pickZhObjectField(bundle.localizedDesc ?? bundle.localizedDescription)
    || pickZhObjectField(bundle.description)
    || (CJK_RE.test(rawLocalizedDesc) ? rawLocalizedDesc : '')
    || (CJK_RE.test(rawDesc) ? rawDesc : '');
  const localizedDesc = upstreamZhDesc || knownZh?.description || '';

  const version = typeof bundle.version === 'string' ? bundle.version.trim() : '';
  const enabled = bundle.enabled !== undefined
    ? Boolean(bundle.enabled)
    : (bundle.selected !== undefined
      ? Boolean(bundle.selected)
      : (bundle.disabled !== undefined ? !bundle.disabled : false));

  return {
    id: bundleName,
    name: localizedName || rawDisplayName || bundleName,
    description: localizedDesc || rawDesc || '',
    version,
    enabled: Boolean(enabled),
    installed: bundle.installed !== undefined ? Boolean(bundle.installed) : true,
    protected: Boolean(
      bundle.protected || bundle.readOnlyReason || bundle.required || PROTECTED_PLUGIN_IDS.has(bundleName),
    ),
    source: String(bundle.source ?? (bundle.official ? 'official' : fallbackSource)),
    category: String(bundle.category ?? 'bundle'),
  };
}

export async function listPluginsSafe(ctx) {
  try {
    const pm = typeof ctx?.get === 'function' ? ctx.get('pluginManager') : null;
    if (!pm) return [];

    if (typeof pm.listBundles === 'function') {
      const raw = await pm.listBundles();
      const arr = Array.isArray(raw)
        ? raw
        : (Array.isArray(raw?.bundles) ? raw.bundles : (Array.isArray(raw?.items) ? raw.items : []));
      return arr
        .filter(item => item && typeof item === 'object')
        .map(item => mapBundleItem(item, 'installed'))
        .filter(Boolean);
    }

    if (typeof pm.listPlugins === 'function') {
      const raw = await pm.listPlugins();
      const arr = Array.isArray(raw)
        ? raw
        : (Array.isArray(raw?.plugins) ? raw.plugins : (Array.isArray(raw?.items) ? raw.items : []));
      return arr
        .filter(item => item && typeof item === 'object')
        .map(item => mapBundleItem(item, 'installed'))
        .filter(item => item && !isInternalCordisPluginId(item.id));
    }

    return [];
  } catch {
    return [];
  }
}

function firstNonEmptyString(...vals) {
  for (const val of vals) {
    if (typeof val === 'string') {
      const trimmed = val.trim();
      if (trimmed) return trimmed;
    }
  }
  return '';
}

function normalizeTimestampMs(val) {
  const normalizeNum = n => {
    if (!Number.isFinite(n) || n <= 0) return 0;
    return n < 1e12 ? Math.round(n * 1000) : Math.round(n);
  };
  if (typeof val === 'number') return normalizeNum(val);
  if (val instanceof Date) return normalizeNum(val.getTime());
  if (typeof val === 'string') {
    const trimmed = val.trim();
    if (!trimmed) return 0;
    const asNum = Number(trimmed);
    if (Number.isFinite(asNum)) return normalizeNum(asNum);
    const parsed = Date.parse(trimmed);
    if (Number.isFinite(parsed)) return normalizeNum(parsed);
  }
  return 0;
}

function unwrapSessionRows(raw) {
  if (Array.isArray(raw)) return raw;
  if (raw instanceof Map) return [...raw.values()];
  if (isPlainObject(raw?.byId)) return Object.values(raw.byId);
  if (raw?.byId instanceof Map) return [...raw.byId.values()];
  if (Array.isArray(raw?.sessions)) return raw.sessions;
  if (Array.isArray(raw?.items)) return raw.items;
  return [];
}

function extractSessionId(row) {
  if (!row || typeof row !== 'object') return '';
  const header = isPlainObject(row.header) ? row.header : {};
  return firstNonEmptyString(header.id, row.id, row.sessionId);
}

function collectArchivedSessionIds(ctx) {
  const archived = new Set();
  const addMany = val => {
    if (!val) return;
    if (val instanceof Set || Array.isArray(val)) {
      for (const item of val) {
        if (typeof item === 'string' && item.trim()) archived.add(item.trim());
      }
    }
  };
  try {
    const reg = typeof ctx?.get === 'function' ? ctx.get('workspaceRegistry') : null;
    if (!reg) return archived;
    if (typeof reg.archivedSessionIds === 'function') {
      addMany(reg.archivedSessionIds());
    } else if (reg.archivedSessionIds && typeof reg.archivedSessionIds.getSnapshot === 'function') {
      addMany(reg.archivedSessionIds.getSnapshot());
    } else {
      addMany(reg.archivedSessionIds);
    }
    if (typeof reg.getSnapshot === 'function') {
      const snap = reg.getSnapshot();
      addMany(snap?.archivedSessionIds);
      if (Array.isArray(snap?.workspaces)) {
        for (const ws of snap.workspaces) addMany(ws?.archivedSessionIds);
      }
    }
    if (typeof reg.list === 'function') {
      const list = reg.list();
      if (Array.isArray(list)) {
        for (const ws of list) addMany(ws?.archivedSessionIds);
      }
    }
  } catch {
    // Ignore optional registry shape differences.
  }
  return archived;
}

function sanitizeSessionTitle(raw) {
  if (typeof raw !== 'string') return '';
  const cleaned = raw.replace(/[\0\r\n]+/g, ' ').trim();
  const chars = Array.from(cleaned);
  return chars.length > 200 ? chars.slice(0, 200).join('') : cleaned;
}

function isValidSafeSessionId(id) {
  return (
    typeof id === 'string' &&
    SAFE_SESSION_ID_RE.test(id) &&
    id !== '.' &&
    id !== '..' &&
    !id.includes('..') &&
    !FORBIDDEN_KEYS.has(id)
  );
}

function parseSessionIdFromUrl(rawUrl) {
  try {
    const rawStr = String(rawUrl || '');
    const pathOnly = rawStr.split(/[?#]/, 1)[0];
    const prefix = '/sm75/sessions/';
    let tail = '';
    if (pathOnly.startsWith(prefix)) {
      tail = pathOnly.slice(prefix.length);
    } else if (pathOnly.startsWith('/') && !pathOnly.startsWith('/sm75/')) {
      tail = pathOnly.slice(1);
    } else {
      return null;
    }
    if (!tail || tail.includes('/') || tail.includes('\\')) return null;
    const decoded = decodeURIComponent(tail);
    if (decoded.includes('/') || decoded.includes('\\')) return null;
    return isValidSafeSessionId(decoded) ? decoded : null;
  } catch {
    return null;
  }
}

export async function listSessionsSafe(ctx) {
  try {
    const sessionsSvc = typeof ctx?.get === 'function' ? ctx.get('sessions') : null;
    if (!sessionsSvc || typeof sessionsSvc.list !== 'function') return [];
    const rows = unwrapSessionRows(await sessionsSvc.list());

    const archivedIds = collectArchivedSessionIds(ctx);
    const wsReg = typeof ctx?.get === 'function' ? ctx.get('workspaceRegistry') : null;
    const out = [];
    const seen = new Set();

    for (const row of rows) {
      if (!row || typeof row !== 'object') continue;
      const header = isPlainObject(row.header) ? row.header : {};
      const id = extractSessionId(row);
      if (!id || seen.has(id)) continue;
      seen.add(id);

      const title = sanitizeSessionTitle(
        firstNonEmptyString(
          row.title,
          header.title,
          row.projectionValues?.title,
          row.projection?.title,
          row.metadata?.title,
          row.name,
          row.summary,
        ),
      );
      const createdAt = normalizeTimestampMs(
        header.createdAt ?? header.timestamp ?? row.createdAt ?? row.timestamp ?? row.ctime,
      );
      const updatedAt = normalizeTimestampMs(
        row.updatedAt ?? header.updatedAt ?? row.lastModifiedAt ?? row.lastMessageAt ?? row.mtime ?? createdAt,
      ) || createdAt;

      let archived = archivedIds.has(id) || Boolean(row.archived ?? header.archived);
      if (!archived && wsReg && typeof wsReg.isArchived === 'function') {
        try {
          archived = Boolean(wsReg.isArchived(id));
        } catch {
          // Ignore optional check errors.
        }
      }

      let busy = Boolean(row.busy);
      if (!busy && typeof ctx?.waterfall === 'function') {
        try {
          const act = await ctx.waterfall('workspace/session-activity', {sessionId: id}, () => Promise.resolve([]));
          busy = Array.isArray(act) ? act.length > 0 : Boolean(act);
        } catch {
          busy = false;
        }
      }

      const rawMsgCount =
        row.messageCount
        ?? header.messageCount
        ?? row.stats?.messageCount
        ?? (Array.isArray(row.messages) ? row.messages.length : 0);
      const messageCount = Number.isFinite(Number(rawMsgCount)) && Number(rawMsgCount) >= 0
        ? Math.floor(Number(rawMsgCount))
        : 0;

      out.push({
        id,
        title,
        createdAt,
        updatedAt,
        archived,
        busy,
        active: false,
        messageCount,
      });
    }

    out.sort((a, b) => {
      const aPrimary = a.updatedAt || a.createdAt || 0;
      const bPrimary = b.updatedAt || b.createdAt || 0;
      if (bPrimary !== aPrimary) return bPrimary - aPrimary;
      if (b.createdAt !== a.createdAt) return b.createdAt - a.createdAt;
      return a.id.localeCompare(b.id);
    });
    return out;
  } catch {
    return [];
  }
}

async function listSkillsSafe(ctx) {
  try {
    const svc = typeof ctx.get === 'function' ? ctx.get('skills') : null;
    if (!svc) return [];
    let raw = null;
    if (typeof svc.snapshot === 'function') {
      raw = await svc.snapshot();
    } else if (typeof svc.list === 'function') {
      raw = await svc.list();
    }
    let items = [];
    if (Array.isArray(raw)) {
      items = raw;
    } else if (raw && Array.isArray(raw.skills)) {
      items = raw.skills;
    } else if (raw && Array.isArray(raw.items)) {
      items = raw.items;
    } else if (raw instanceof Map) {
      items = [...raw.values()];
    }
    return items
      .filter(item => item && typeof item === 'object')
      .map(item => {
        const rawPath = String(item.path ?? item.filePath ?? '');
        const isWorkspacePath = /(?:^|[\\/])\.dsh[\\/]skills[\\/]/.test(rawPath);
        const rawSource = String(
          item.source ?? item.scope ?? item.origin ?? (isWorkspacePath ? 'workspace' : 'bundled'),
        );
        const lowerSource = rawSource.toLowerCase();
        const isWorkspace = isWorkspacePath || lowerSource === 'workspace' || lowerSource === 'project' || lowerSource === 'local';
        let slug = String(item.slug ?? item.id ?? '').trim();
        if (!slug && isWorkspacePath) {
          const match = rawPath.match(/\.dsh[\\/]skills[\\/]([^\\/]+)/);
          if (match) slug = match[1];
        }
        if (!slug) {
          slug = String(item.name ?? '')
            .trim()
            .toLowerCase()
            .replace(/[^a-z0-9._-]+/g, '-')
            .replace(/^-+|-+$/g, '') || 'skill';
        }
        return {
          slug,
          name: String(item.name ?? item.title ?? slug),
          description: typeof item.description === 'string'
            ? item.description
            : (typeof item.summary === 'string' ? item.summary : ''),
          source: isWorkspace ? 'workspace' : rawSource,
          editable: typeof item.editable === 'boolean' ? item.editable : isWorkspace,
        };
      });
  } catch {
    return [];
  }
}

// The managed local provider is written through Harness's native settings
// service. A CLI config override would prevent subsequent Models-page edits.
export const inject = ['loader', 'settings', 'webServer'];
export function apply(ctx, config = {}) {
  let ready = false;
  let failed = false;
  let stage = 'waiting-for-plugins';
  let failure;
  let pending;
  let retryAfter = 0;
  const role = String(config?.role ?? process.env.SM75_DSH_ROLE ?? 'user').trim().toLowerCase() === 'admin'
    ? 'admin'
    : 'user';
  const ownsHost = resolveOwnsHost({...config, role}, process.env);
  const allowedBaseUrls = new Set([DEFAULT_ENGINE_BASE_URL]);
  const initialBaseUrl = normalizeLoopbackV1Url(config.provider?.baseURL);
  const envBaseUrl = normalizeLoopbackV1Url(process.env.SM75_DSH_ENGINE_URL);
  if (initialBaseUrl) allowedBaseUrls.add(initialBaseUrl);
  if (envBaseUrl) allowedBaseUrls.add(envBaseUrl);
  const send = (res, value, status = 200) => {
    res.writeHead(status, {'content-type': 'application/json', 'cache-control': 'no-store'});
    res.end(JSON.stringify(value));
  };
  ctx.webServer.register({kind: 'exact', path: '/sm75/ready', handler: (_req, res) => {
    // A new open can retry a released writer lock without restarting Harness.
    // Never remove a lock: only its operator or owner can establish ownership.
    if (failed && failure?.code === 'CONFIG_LOCK_TIMEOUT' && Date.now() >= retryAfter)
      void initialize();
    const missing = typeof ctx.get === 'function' ? ['sessions','workspaceRegistry','sessionController'].filter(name=>{try{return !ctx.get(name);}catch{return true;}}) : [];
    const usable = ready && !missing.length;
    send(res, {
      ready: usable,
      failed,
      stage: ready && missing.length ? 'workbench-services:' + missing.join(',') : stage,
      role,
      ownsHost,
      harnessVersion: HARNESS_VERSION,
      ...(failure ? {failure} : {}),
    }, usable ? 200 : 503);
  }});
  ctx.webServer.register({kind: 'exact', path: '/sm75/configured-models', handler: (_req, res) => {
    const section = ctx.settings.describe().find(row => row.ns === 'llm-pi-ai');
    const models = [];
    for (const [provider, value] of Object.entries(section?.value?.providers || {}))
      for (const model of value.models || []) models.push({
        id: `${provider}/${model.id}`,
        name: (typeof model.name === 'string' && model.name.trim()) ? model.name.trim() : model.id,
        provider,
        // Deliberately whitelist presentation fields; never return credentials.
        api: model.api || value.api,
        reasoningEfforts: model.reasoningEfforts,
        defaultReasoningEffort: value.reasoning,
        reasoning: Boolean(model.reasoningEfforts),
        model: {
          id: model.id,
          reasoning: Boolean(model.reasoningEfforts),
          reasoningEfforts: model.reasoningEfforts,
          defaultReasoningEffort: value.reasoning,
          maxTokens: model.maxTokens,
        },
        config: {
          api: value.api,
          defaultMaxTokens: value.defaultMaxTokens,
          defaultReasoningEffort: value.reasoning,
          ...(provider === 'sm75-local' ? {baseURL: config.provider?.baseURL} : {}),
        },
      });
    send(res, {models});
  }});
  const authorized = req => {
    const key = process.env.SM75_WORKBENCH_CONTROL_KEY || '';
    if (!key) return false;
    const expected = Buffer.from('Bearer ' + key);
    const received = Buffer.from(req.headers.authorization || '');
    return expected.length === received.length && timingSafeEqual(expected, received);
  };
  const activity = async () => {
    const service = typeof ctx.get === 'function' ? ctx.get('sessions') : null;
    if (!service || typeof service.list !== 'function') throw Error('会话服务尚未就绪');
    const sessions = unwrapSessionRows(await service.list());
    for (const session of sessions) {
      const sessionId = extractSessionId(session);
      if (!sessionId) continue;
      const active = await ctx.waterfall('workspace/session-activity', {sessionId}, () => Promise.resolve([]));
      if (Array.isArray(active) ? active.length > 0 : Boolean(active)) return true;
    }
    return false;
  };
  ctx.webServer.register({kind:'exact',path:'/sm75/activity',handler:async (req,res)=>{
    if (req.method !== 'GET' || !authorized(req)) return send(res,{error:'Unauthorized'},401);
    try {send(res,{busy:await activity()});} catch {send(res,{error:'无法检查工作台任务状态'},503);}
  }});
  ctx.webServer.register({kind:'exact',path:'/sm75/model',handler:async (req,res)=>{
    if (req.method !== 'POST' || !authorized(req)) return send(res,{error:'Unauthorized'},401);
    let incomingEngineKey;
    try {
      if (pending) await pending;
      if (!ready) return send(res,{error:'工作台尚未就绪'},503);
      if (await activity()) return send(res,{error:'工作台仍有任务运行'},409);
      const parsed = await readJsonBody(req, MAX_CONTROL_BODY_BYTES);
      if (typeof parsed?.engineKey === 'string') incomingEngineKey = parsed.engineKey;
      const next = normalizeModelUpdatePayload(parsed, config, allowedBaseUrls);
      const sanitizedNextProvider = next.provider;
      const previous={provider:config.provider,defaultModel:config.defaultModel};
      try {
        await ctx.settings.mutate('llm-pi-ai',[{op:'set',path:['providers','sm75-local'],value:sanitizedNextProvider}]);
        await ctx.settings.replace('agent-default-model',next.defaultModel);
      } catch(error) {
        await ctx.settings.mutate('llm-pi-ai',[{op:'set',path:['providers','sm75-local'],value:previous.provider}]).catch(()=>{});
        throw error;
      }
      if (next.engineKey !== undefined) process.env.SM75_ENGINE_KEY=next.engineKey;
      config.provider=sanitizedNextProvider; config.defaultModel=next.defaultModel;
      setManagedModel(next.defaultModel);
      send(res,{ok:true});
    } catch (err) {
      ctx.logger.error('SM75 model update failed: ' + redactMessage(err?.message || err, [incomingEngineKey]));
      send(res,{error:'工作台模型连接更新失败'},503);
    }
  }});
  ctx.webServer.register({kind: 'exact', path: '/sm75/capabilities', handler: async (req, res) => {
    if (!authorized(req)) return send(res, {error: 'Unauthorized'}, 401);
    if (req.method !== 'GET') return send(res, {error: 'Method Not Allowed'}, 405);
    try {
      const busy = await activity().catch(() => false);
      const defaultModelVal = getSettingsSectionValue(ctx, 'agent-default-model');
      const llmVal = getSettingsSectionValue(ctx, 'llm-pi-ai');
      const localProvider = llmVal?.providers?.['sm75-local'];
      const activeModel =
        defaultModelVal?.model ??
        config.defaultModel?.model ??
        localProvider?.models?.[0]?.id ??
        config.provider?.models?.[0]?.id ??
        null;
      const defaultThinkingEffort =
        defaultModelVal?.reasoningEffort ??
        localProvider?.reasoning ??
        config.defaultModel?.reasoningEffort ??
        config.provider?.reasoning ??
        null;

      const mcpVal = getSettingsSectionValue(ctx, 'mcp-manager');
      const rawServers = isPlainObject(mcpVal?.servers) ? mcpVal.servers : {};
      const serverEntries = Object.entries(rawServers).filter(([k]) => isSafeObjectKey(k));
      const mcpCount = serverEntries.length;
      const enabledMcpCount = serverEntries.filter(([, entry]) => !isPlainObject(entry) || entry.enabled !== false).length;

      const plugins = await listPluginsSafe(ctx);
      const skills = await listSkillsSafe(ctx);

      let sessionCount = 0;
      try {
        const sessionsSvc = typeof ctx.get === 'function' ? ctx.get('sessions') : null;
        if (sessionsSvc && typeof sessionsSvc.list === 'function') {
          const listed = unwrapSessionRows(await sessionsSvc.list());
          const ids = new Set();
          for (const row of listed) {
            const sid = extractSessionId(row);
            if (sid) ids.add(sid);
          }
          sessionCount = ids.size;
        }
      } catch {
        sessionCount = 0;
      }

      send(res, {
        ok: true,
        harnessVersion: HARNESS_VERSION,
        role,
        ownsHost,
        busy,
        activeModel,
        defaultThinkingEffort,
        mcpCount,
        enabledMcpCount,
        pluginCount: plugins.length,
        skillCount: skills.length,
        sessionCount,
      });
    } catch (err) {
      ctx.logger.error('SM75 capabilities query failed: ' + redactMessage(err?.message || err));
      send(res, {error: '无法读取工作台能力状态'}, 503);
    }
  }});
  ctx.webServer.register({kind: 'exact', path: '/sm75/mcp', handler: async (req, res) => {
    if (!authorized(req)) return send(res, {error: 'Unauthorized'}, 401);
    const method = String(req.method || 'GET').toUpperCase();
    try {
      if (method === 'GET') {
        const mcpVal = getSettingsSectionValue(ctx, 'mcp-manager');
        const rawServers = isPlainObject(mcpVal?.servers) ? mcpVal.servers : {};
        const liveTools = collectLiveToolNames(ctx);
        const servers = Object.entries(rawServers)
          .filter(([id]) => isSafeObjectKey(id))
          .sort(([a], [b]) => a.localeCompare(b))
          .map(([id, entry]) => redactMcpServer(id, entry, liveTools));
        return send(res, {ok: true, servers});
      }
      if (method === 'PUT') {
        const body = await readJsonBody(req, MAX_CONTROL_BODY_BYTES);
        const mcpVal = getSettingsSectionValue(ctx, 'mcp-manager');
        const rawServers = isPlainObject(mcpVal?.servers) ? mcpVal.servers : {};
        const existingEntry = typeof body?.id === 'string' && isPlainObject(rawServers[body.id.trim()])
          ? rawServers[body.id.trim()]
          : null;
        const {id, entry} = validateAndBuildMcpEntry(body, existingEntry);
        try {
          await ctx.settings.mutate('mcp-manager', [{op: 'set', path: ['servers', id], value: entry}]);
        } catch {
          const nextServers = {};
          for (const [k, v] of Object.entries(rawServers)) {
            if (isSafeObjectKey(k)) nextServers[k] = v;
          }
          nextServers[id] = entry;
          await ctx.settings.mutate('mcp-manager', [{op: 'set', path: ['servers'], value: nextServers}]);
        }
        const liveTools = collectLiveToolNames(ctx);
        return send(res, {ok: true, server: redactMcpServer(id, entry, liveTools)});
      }
      if (method === 'DELETE') {
        const parsedUrl = new URL(req.url || '/sm75/mcp', 'http://127.0.0.1');
        let id = (parsedUrl.searchParams.get('id') || '').trim();
        if (!id) {
          const body = await readJsonBody(req, MAX_CONTROL_BODY_BYTES);
          if (typeof body?.id === 'string') id = body.id.trim();
        }
        if (!isValidSafeMcpId(id)) {
          return send(res, {error: '无效的 MCP 服务器标识'}, 400);
        }
        const mcpVal = getSettingsSectionValue(ctx, 'mcp-manager');
        const rawServers = isPlainObject(mcpVal?.servers) ? mcpVal.servers : {};
        const existed = Object.prototype.hasOwnProperty.call(rawServers, id);
        const nextServers = {};
        for (const [k, v] of Object.entries(rawServers)) {
          if (k !== id && isSafeObjectKey(k)) nextServers[k] = v;
        }
        await ctx.settings.mutate('mcp-manager', [{op: 'set', path: ['servers'], value: nextServers}]);
        return send(res, {ok: true, id, deleted: existed});
      }
      return send(res, {error: 'Method Not Allowed'}, 405);
    } catch (err) {
      const status = Number.isInteger(err?.statusCode) ? err.statusCode : 503;
      if (status >= 500) {
        ctx.logger.error('SM75 MCP control failed: ' + redactMessage(err?.message || err));
      }
      return send(res, {error: status < 500 ? String(err?.message || '无效的 MCP 请求') : '工作台 MCP 操作失败'}, status);
    }
  }});
  ctx.webServer.register({kind: 'exact', path: '/sm75/plugins', handler: async (req, res) => {
    if (!authorized(req)) return send(res, {error: 'Unauthorized'}, 401);
    if (req.method !== 'GET') return send(res, {error: 'Method Not Allowed'}, 405);
    try {
      const plugins = await listPluginsSafe(ctx);
      send(res, {ok: true, canManage: ownsHost, plugins});
    } catch (err) {
      ctx.logger.error('SM75 plugins list failed: ' + redactMessage(err?.message || err));
      send(res, {error: '无法读取工作台插件列表'}, 503);
    }
  }});
  ctx.webServer.register({kind: 'exact', path: '/sm75/plugins/toggle', handler: async (req, res) => {
    if (!authorized(req)) return send(res, {error: 'Unauthorized'}, 401);
    if (req.method !== 'POST') return send(res, {error: 'Method Not Allowed'}, 405);
    if (ownsHost !== true || role !== 'admin') {
      return send(res, {error: '仅管理员可管理工作台插件'}, 403);
    }
    try {
      const body = await readJsonBody(req, MAX_CONTROL_BODY_BYTES);
      if (!isPlainObject(body)) return send(res, {error: '无效的插件开关请求'}, 400);
      const id = typeof body.id === 'string' ? body.id.trim() : '';
      if (!id || !SAFE_PLUGIN_ID_RE.test(id) || id.includes('..') || FORBIDDEN_KEYS.has(id)) {
        return send(res, {error: '无效的插件标识'}, 400);
      }
      if (typeof body.enabled !== 'boolean') {
        return send(res, {error: 'enabled 必须为布尔值'}, 400);
      }
      const enabled = Boolean(body.enabled);
      if (PROTECTED_PLUGIN_IDS.has(id) || isInternalCordisPluginId(id)) {
        return send(res, {error: '禁止修改受保护或内置核心插件'}, 403);
      }
      const pm = typeof ctx.get === 'function' ? ctx.get('pluginManager') : null;
      const hasToggleFn = Boolean(
        pm && (
          typeof pm.setBundleEnabled === 'function'
          || typeof pm.selectBundle === 'function'
          || typeof pm.setPluginEnabled === 'function'
        ),
      );
      if (!hasToggleFn) {
        return send(res, {error: '工作台插件管理服务暂不可用'}, 503);
      }
      const currentPlugins = await listPluginsSafe(ctx);
      const targetPlugin = currentPlugins.find(item => item.id === id);
      if (!targetPlugin) {
        return send(res, {error: '禁止修改未知或未注册的插件命名空间'}, 403);
      }
      if (targetPlugin.protected) {
        return send(res, {error: '禁止修改受保护的工作台插件'}, 403);
      }
      if (typeof pm.setBundleEnabled === 'function') {
        await pm.setBundleEnabled(id, enabled);
      } else if (typeof pm.selectBundle === 'function') {
        await pm.selectBundle(id, enabled);
      } else {
        await pm.setPluginEnabled(id, enabled);
      }
      send(res, {ok: true, id, enabled});
    } catch (err) {
      const status = Number.isInteger(err?.statusCode) ? err.statusCode : 503;
      if (status >= 500) {
        ctx.logger.error('SM75 plugin toggle failed: ' + redactMessage(err?.message || err));
      }
      send(res, {error: status < 500 ? String(err?.message || '无效的插件请求') : '切换插件状态失败'}, status);
    }
  }});
  ctx.webServer.register({kind: 'exact', path: '/sm75/skills', handler: async (req, res) => {
    if (!authorized(req)) return send(res, {error: 'Unauthorized'}, 401);
    if (req.method !== 'GET') return send(res, {error: 'Method Not Allowed'}, 405);
    try {
      const skills = await listSkillsSafe(ctx);
      send(res, {ok: true, skills});
    } catch (err) {
      ctx.logger.error('SM75 skills list failed: ' + redactMessage(err?.message || err));
      send(res, {error: '无法读取工作台技能列表'}, 503);
    }
  }});
  const handleNewSession = async (req, res) => {
    if (!authorized(req)) return send(res, {error: 'Unauthorized'}, 401);
    if (req.method !== 'POST') return send(res, {error: 'Method Not Allowed'}, 405);
    try {
      const body = await readJsonBody(req, MAX_CONTROL_BODY_BYTES);
      const title = typeof body?.title === 'string' ? sanitizeSessionTitle(body.title) : '';
      const createOpts = title ? {title} : {};
      const ctrl = typeof ctx.get === 'function' ? ctx.get('sessionController') : null;
      const sessionsSvc = typeof ctx.get === 'function' ? ctx.get('sessions') : null;
      let created = null;
      try {
        if (ctrl && typeof ctrl.createSession === 'function') {
          created = await ctrl.createSession(createOpts);
        } else if (ctrl && typeof ctrl.startSession === 'function') {
          created = await ctrl.startSession(createOpts);
        } else if (ctrl && typeof ctrl.create === 'function') {
          created = await ctrl.create(createOpts);
        } else if (sessionsSvc && typeof sessionsSvc.create === 'function') {
          created = await sessionsSvc.create(createOpts);
        }
      } catch {
        created = null;
      }
      const createdObj = isPlainObject(created?.session) ? created.session : created;
      const createdHeader = isPlainObject(createdObj?.header) ? createdObj.header : {};
      const createdId = typeof created === 'string'
        ? created.trim()
        : firstNonEmptyString(
          created?.header?.id,
          created?.session?.header?.id,
          created?.session?.id,
          created?.id,
          created?.sessionId,
        );
      if (createdId && isValidSafeSessionId(createdId)) {
        const createdAt = normalizeTimestampMs(
          createdHeader.createdAt ?? createdObj?.createdAt ?? created?.createdAt,
        ) || Date.now();
        const updatedAt = normalizeTimestampMs(
          createdObj?.updatedAt ?? createdHeader.updatedAt ?? created?.updatedAt,
        ) || createdAt;
        return send(res, {
          ok: true,
          mode: 'server',
          id: createdId,
          session: {
            id: createdId,
            title: sanitizeSessionTitle(
              firstNonEmptyString(
                createdObj?.title,
                createdHeader.title,
                createdObj?.projectionValues?.title,
                createdObj?.projection?.title,
                createdObj?.metadata?.title,
                created?.title,
                title,
              ),
            ),
            createdAt,
            updatedAt,
            archived: false,
            busy: false,
            active: false,
            messageCount: 0,
          },
        });
      }
      return send(res, {ok: true, mode: 'client-reset'});
    } catch (err) {
      const status = Number.isInteger(err?.statusCode) ? err.statusCode : 503;
      if (status >= 500) {
        ctx.logger.error('SM75 session create failed: ' + redactMessage(err?.message || err));
      }
      return send(res, {error: status < 500 ? String(err?.message || '无效的会话创建请求') : '创建会话失败'}, status);
    }
  };
  ctx.webServer.register({kind: 'exact', path: '/sm75/sessions', handler: async (req, res) => {
    if (!authorized(req)) return send(res, {error: 'Unauthorized'}, 401);
    if (req.method !== 'GET') return send(res, {error: 'Method Not Allowed'}, 405);
    try {
      const sessions = await listSessionsSafe(ctx);
      send(res, {ok: true, sessions});
    } catch (err) {
      ctx.logger.error('SM75 sessions list failed: ' + redactMessage(err?.message || err));
      send(res, {error: '无法读取工作台会话列表'}, 503);
    }
  }});
  ctx.webServer.register({kind: 'exact', path: '/sm75/sessions/new', handler: handleNewSession});
  ctx.webServer.register({kind: 'prefix', path: '/sm75/sessions/', handler: async (req, res) => {
    if (!authorized(req)) return send(res, {error: 'Unauthorized'}, 401);
    const method = String(req.method || 'GET').toUpperCase();
    const sessionId = parseSessionIdFromUrl(req.url);
    if (sessionId === 'new' && method === 'POST') {
      return handleNewSession(req, res);
    }
    if (!sessionId) {
      return send(res, {error: '无效的会话标识'}, 400);
    }
    try {
      const wsReg = typeof ctx.get === 'function' ? ctx.get('workspaceRegistry') : null;
      const sessionsSvc = typeof ctx.get === 'function' ? ctx.get('sessions') : null;
      const sessionCtrl = typeof ctx.get === 'function' ? ctx.get('sessionController') : null;

      if (method === 'PATCH') {
        const body = await readJsonBody(req, MAX_CONTROL_BODY_BYTES);
        if (!isPlainObject(body)) {
          return send(res, {error: '无效的会话更新请求'}, 400);
        }
        const hasTitle = body.title !== undefined;
        const hasArchived = body.archived !== undefined;
        if (!hasTitle && !hasArchived) {
          return send(res, {error: '至少需要提供 title 或 archived 字段'}, 400);
        }
        let nextTitle;
        if (hasTitle) {
          if (typeof body.title !== 'string') {
            return send(res, {error: 'title 必须为字符串'}, 400);
          }
          if (/[\0\r\n]/.test(body.title)) {
            return send(res, {error: 'title 包含非法控制字符'}, 400);
          }
          nextTitle = body.title.trim();
          if (!nextTitle || Array.from(nextTitle).length > 200) {
            return send(res, {error: 'title 长度必须为 1 到 200 个字符'}, 400);
          }
        }
        if (hasArchived && typeof body.archived !== 'boolean') {
          return send(res, {error: 'archived 必须为布尔值'}, 400);
        }

        const currentSessions = await listSessionsSafe(ctx);
        const existing = currentSessions.find(item => item.id === sessionId) || null;
        const archivedIds = collectArchivedSessionIds(ctx);
        if (!existing && !archivedIds.has(sessionId)) {
          return send(res, {error: '未找到指定会话'}, 404);
        }

        let runArchiveOp = null;
        if (hasArchived) {
          if (body.archived) {
            if (wsReg && typeof wsReg.archiveSession === 'function') {
              runArchiveOp = () => wsReg.archiveSession(sessionId, {stopActivity: false});
            } else if (wsReg && typeof wsReg.archive === 'function') {
              runArchiveOp = () => wsReg.archive(sessionId);
            } else if (sessionCtrl && typeof sessionCtrl.archiveSession === 'function') {
              runArchiveOp = () => sessionCtrl.archiveSession(sessionId);
            } else {
              return send(res, {error: '工作台归档服务暂不可用'}, 503);
            }
          } else if (wsReg && typeof wsReg.unarchiveSession === 'function') {
            runArchiveOp = () => wsReg.unarchiveSession(sessionId);
          } else if (wsReg && typeof wsReg.restoreSession === 'function') {
            runArchiveOp = () => wsReg.restoreSession(sessionId);
          } else if (wsReg && typeof wsReg.unarchive === 'function') {
            runArchiveOp = () => wsReg.unarchive(sessionId);
          } else if (sessionCtrl && typeof sessionCtrl.unarchiveSession === 'function') {
            runArchiveOp = () => sessionCtrl.unarchiveSession(sessionId);
          } else {
            return send(res, {error: '工作台取消归档服务暂不可用'}, 503);
          }
        }

        let runRenameOp = null;
        if (hasTitle) {
          if (sessionsSvc && typeof sessionsSvc.rename === 'function') {
            runRenameOp = () => sessionsSvc.rename(sessionId, nextTitle);
          } else if (sessionsSvc && typeof sessionsSvc.setTitle === 'function') {
            runRenameOp = () => sessionsSvc.setTitle(sessionId, nextTitle);
          } else if (sessionsSvc && typeof sessionsSvc.updateTitle === 'function') {
            runRenameOp = () => sessionsSvc.updateTitle(sessionId, nextTitle);
          } else if (sessionsSvc && typeof sessionsSvc.renameSession === 'function') {
            runRenameOp = () => sessionsSvc.renameSession(sessionId, nextTitle);
          } else if (sessionCtrl && typeof sessionCtrl.renameSession === 'function') {
            runRenameOp = () => sessionCtrl.renameSession(sessionId, nextTitle);
          } else if (sessionCtrl && typeof sessionCtrl.rename === 'function') {
            runRenameOp = () => sessionCtrl.rename(sessionId, nextTitle);
          } else if (sessionCtrl && typeof sessionCtrl.setTitle === 'function') {
            runRenameOp = () => sessionCtrl.setTitle(sessionId, nextTitle);
          } else if (sessionCtrl && typeof sessionCtrl.updateTitle === 'function') {
            runRenameOp = () => sessionCtrl.updateTitle(sessionId, nextTitle);
          } else if (wsReg && typeof wsReg.renameSession === 'function') {
            runRenameOp = () => wsReg.renameSession(sessionId, nextTitle);
          } else {
            return send(res, {error: '工作台重命名服务暂不可用'}, 503);
          }
        }

        if (runArchiveOp) await runArchiveOp();
        if (runRenameOp) await runRenameOp();

        return send(res, {
          ok: true,
          id: sessionId,
          title: hasTitle ? nextTitle : (existing?.title ?? ''),
          archived: hasArchived ? body.archived : Boolean(existing?.archived),
        });
      }

      if (method === 'DELETE') {
        if (sessionsSvc && typeof sessionsSvc.list === 'function') {
          const currentSessions = await listSessionsSafe(ctx);
          const exists = currentSessions.some(item => item.id === sessionId);
          const archivedIds = collectArchivedSessionIds(ctx);
          if (!exists && !archivedIds.has(sessionId)) {
            return send(res, {error: '未找到指定会话'}, 404);
          }
        }
        let isBusy = false;
        if (typeof ctx.waterfall === 'function') {
          const act = await ctx.waterfall('workspace/session-activity', {sessionId}, () => Promise.resolve([]));
          isBusy = Array.isArray(act) ? act.length > 0 : Boolean(act);
        }
        if (isBusy) {
          return send(res, {error: '该会话仍有任务正在运行，请先停止后再删除'}, 409);
        }
        if (wsReg && typeof wsReg.archiveSession === 'function') {
          await wsReg.archiveSession(sessionId, {stopActivity: false});
        } else if (sessionsSvc && typeof sessionsSvc.delete === 'function') {
          await sessionsSvc.delete(sessionId);
        } else if (sessionCtrl && typeof sessionCtrl.deleteSession === 'function') {
          await sessionCtrl.deleteSession(sessionId);
        } else {
          return send(res, {error: '工作台会话删除服务暂不可用'}, 503);
        }
        return send(res, {ok: true, id: sessionId, deleted: true});
      }

      return send(res, {error: 'Method Not Allowed'}, 405);
    } catch (err) {
      const status = Number.isInteger(err?.statusCode) ? err.statusCode : 503;
      if (status >= 500) {
        ctx.logger.error('SM75 session control failed: ' + redactMessage(err?.message || err));
      }
      return send(res, {error: status < 500 ? String(err?.message || '无效的会话操作请求') : '工作台会话操作失败'}, status);
    }
  }});
  const settle = async () => {
    if (ctx.loader && typeof ctx.loader.await === 'function') {
      await ctx.loader.await();
    }
    if (!config.provider || !config.defaultModel) throw Error('SM75 managed model configuration is missing');
    const archHint = String(config.arch ?? process.env.SM75_DSH_ARCH ?? '').trim();
    const sanitizedProvider = sanitizeProviderForDsh(config.provider, archHint);
    const primaryModelId = String(config.defaultModel.model || sanitizedProvider.models?.[0]?.id || '').trim();
    const derived = deriveThinkingConfig(primaryModelId, archHint);
    const normalizedDefaultModel = {
      provider: 'sm75-local',
      model: primaryModelId,
      reasoningEffort:
        typeof config.defaultModel.reasoningEffort === 'string' && config.defaultModel.reasoningEffort.trim()
          ? config.defaultModel.reasoningEffort.trim()
          : (sanitizedProvider.reasoning || derived.reasoning),
    };
    stage = 'local-provider';
    const existingLlm = getSettingsSectionValue(ctx, 'llm-pi-ai');
    const existingProvider = existingLlm?.providers?.['sm75-local'];
    if (!stableJsonEqual(existingProvider, sanitizedProvider)) {
      await ctx.settings.mutate('llm-pi-ai', [{op: 'set', path: ['providers', 'sm75-local'], value: sanitizedProvider}]);
    }
    stage = 'default-model';
    const existingDefaultModel = getSettingsSectionValue(ctx, 'agent-default-model');
    if (!stableJsonEqual(existingDefaultModel, normalizedDefaultModel)) {
      await ctx.settings.replace('agent-default-model', normalizedDefaultModel);
    }
    try {
      const localeVal = getSettingsSectionValue(ctx, 'locale');
      if (!localeVal?.preference && typeof ctx.settings?.mutate === 'function') {
        await ctx.settings.mutate('locale', [{op: 'set', path: ['preference'], value: 'zh'}]);
      }
    } catch {
      // locale namespace may only be registered on the client plugin; ignore safely.
    }
    config.provider = sanitizedProvider;
    config.defaultModel = normalizedDefaultModel;
    setManagedModel(normalizedDefaultModel);
    ready = true;
    stage = 'ready';
  };
  const initialize = () => {
    if (pending) return pending;
    failed = false;
    failure = undefined;
    stage = 'waiting-for-plugins';
    pending = settle().catch(error => {
    failure = {stage, kind:error?.name || 'Error',
      code:typeof error?.code==='string' && /^[A-Z_]+$/.test(error.code) ? error.code : 'SETUP_FAILED'};
    // Diagnostics describe the failing stage, never provider values or secrets.
    const message=String(error?.message || '');
    if(message.startsWith('atomic-write: timed out waiting for the writer lock at ')) {
      failure.code='CONFIG_LOCK_TIMEOUT';
      failure.reason='工作台配置写入锁被占用，请检查锁的持有进程';
    }
    if(/^(?:Configuration|No configurable plugin entry|Plugin entry|Config field|Service |Cannot access|Missing dependency)/.test(message))
      failure.reason=message.split('\n')[0].slice(0,200);
    failed = true;
    retryAfter = Date.now() + 3000;
    ctx.logger.error('SM75 local model setup failed at ' + stage + ' (' + failure.code + ')');
    }).finally(() => { pending = undefined; });
    return pending;
  };
  void initialize();
}
