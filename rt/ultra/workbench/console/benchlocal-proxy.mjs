import crypto from 'node:crypto';
import http from 'node:http';
import https from 'node:https';
import {applyGeneration, requestSettings, redactBenchLocal} from './benchlocal-contract.mjs';

const PREFIX = '/benchlocal-inference/v1';
const RUN_HARD_CAP_MS = 24 * 3600 * 1000;
const DEFAULT_STREAM_IDLE_MS = 120_000;
const DEFAULT_HEARTBEAT_MS = 5_000;
const DEFAULT_MAX_AUDIT_BYTES = 256 * 1024;
const DEFAULT_MAX_REQUESTS_PER_SCENARIO = 40;
const MAX_TRANSIENT_ATTEMPTS = 3;
const RETRYABLE_HTTP_STATUSES = new Set([429, 502, 503, 504]);
const RETRYABLE_ERROR_RE = /ECONNRESET|EPIPE|ECONNREFUSED|ETIMEDOUT|UND_ERR_|socket hang up|fetch failed|premature close|other side closed/i;
const SCOPED_TOKEN_PREFIX = 'bl2.';

const noKeepAliveHttpAgent = new http.Agent({keepAlive: false});
const noKeepAliveHttpsAgent = new https.Agent({keepAlive: false});

export function tuneHttpServer(server) {
  if (!server) return server;
  server.requestTimeout = 0;
  server.headersTimeout = 0;
  server.keepAliveTimeout = 65_000;
  return server;
}

export function createScopedToken(secret, runId, packId, scenarioId) {
  const payload = Buffer.from(JSON.stringify([runId, packId, scenarioId]), 'utf8').toString('base64url');
  const sig = crypto.createHmac('sha256', String(secret)).update(payload).digest('base64url');
  return `${SCOPED_TOKEN_PREFIX}${payload}.${sig}`;
}

export function redactScopedTokens(value) {
  if (typeof value === 'string') {
    return value.replace(/\bbl2\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b/g, '[redacted]');
  }
  return value;
}

function verifyScopedToken(token, runsMap) {
  if (typeof token !== 'string' || !token.startsWith(SCOPED_TOKEN_PREFIX)) return null;
  const rest = token.slice(SCOPED_TOKEN_PREFIX.length);
  const dot = rest.indexOf('.');
  if (dot <= 0 || dot >= rest.length - 1) return null;
  const payload = rest.slice(0, dot);
  const sig = rest.slice(dot + 1);
  let tuple;
  try {
    tuple = JSON.parse(Buffer.from(payload, 'base64url').toString('utf8'));
  } catch {
    return null;
  }
  if (!Array.isArray(tuple) || tuple.length !== 3) return null;
  const [runId, packId, scenarioId] = tuple;
  if (typeof runId !== 'string' || typeof packId !== 'string' || typeof scenarioId !== 'string') return null;
  const run = runsMap.get(runId);
  if (!run || run.expires < Date.now()) return null;
  const expected = crypto.createHmac('sha256', String(run.secret)).update(payload).digest('base64url');
  const gotBuf = Buffer.from(sig);
  const expBuf = Buffer.from(expected);
  if (gotBuf.length !== expBuf.length || !crypto.timingSafeEqual(gotBuf, expBuf)) return null;
  const pack = run.packsById.get(packId);
  if (!pack || !Array.isArray(pack.scenarios) || !pack.scenarios.some(s => s.id === scenarioId)) return null;
  return {
    runId,
    pack,
    scenarioId,
    options: run.options,
    context: run.context,
    onAudit: run.onAudit,
    onHeartbeat: run.onHeartbeat,
    requests: run.requests,
    scenarioCounts: run.scenarioCounts,
    expires: run.expires,
    isRunScoped: true,
  };
}

function streamHttpRequest(urlStr, {method = 'GET', headers = {}, body = null, signal = null} = {}) {
  return new Promise((resolve, reject) => {
    const u = new URL(urlStr);
    const isHttps = u.protocol === 'https:';
    const transport = isHttps ? https : http;
    const payload = body == null ? null : (Buffer.isBuffer(body) ? body : Buffer.from(body, 'utf8'));
    const reqHeaders = {...headers};
    if (payload && reqHeaders['Content-Length'] == null && reqHeaders['content-length'] == null) {
      reqHeaders['Content-Length'] = String(payload.length);
    }
    let settled = false;
    const onAbort = () => {
      const err = signal.reason instanceof Error
        ? signal.reason
        : Object.assign(Error('Aborted'), {name: 'AbortError'});
      req.destroy(err);
      if (!settled) {
        settled = true;
        reject(err);
      }
    };
    const req = transport.request({
      protocol: u.protocol,
      hostname: u.hostname,
      port: u.port || (isHttps ? 443 : 80),
      path: u.pathname + u.search,
      method,
      headers: reqHeaders,
      agent: isHttps ? noKeepAliveHttpsAgent : noKeepAliveHttpAgent,
      timeout: 0,
    }, res => {
      if (settled) return;
      settled = true;
      res.on('close', () => { if (signal) signal.removeEventListener('abort', onAbort); });
      resolve({
        status: res.statusCode || 0,
        headers: {get: k => res.headers[String(k).toLowerCase()] ?? null},
        body: res,
      });
    });
    if (signal) {
      if (signal.aborted) {
        onAbort();
        return;
      }
      signal.addEventListener('abort', onAbort, {once: true});
    }
    req.on('error', err => {
      if (signal) signal.removeEventListener('abort', onAbort);
      if (!settled) {
        settled = true;
        reject(err);
      }
    });
    if (payload) req.write(payload);
    req.end();
  });
}

function parseRetryAfterMs(headerValue) {
  if (!headerValue) return null;
  const trimmed = String(headerValue).trim();
  const secs = Number(trimmed);
  if (Number.isFinite(secs) && secs >= 0) {
    return Math.min(30_000, Math.max(500, Math.round(secs * 1000)));
  }
  const ts = Date.parse(trimmed);
  if (Number.isFinite(ts)) {
    const delta = ts - Date.now();
    if (delta > 0) return Math.min(30_000, Math.max(500, delta));
  }
  return null;
}

function sleepWithSignal(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason instanceof Error ? signal.reason : Object.assign(Error('Aborted'), {name: 'AbortError'}));
      return;
    }
    const timer = setTimeout(() => {
      if (signal) signal.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal.reason instanceof Error ? signal.reason : Object.assign(Error('Aborted'), {name: 'AbortError'}));
    };
    if (signal) signal.addEventListener('abort', onAbort, {once: true});
  });
}

function classifyErrorKind({status, error, idleTimedOut, clientAborted}) {
  if (clientAborted) return 'cancelled';
  if (idleTimedOut) return 'timeout';
  if (status === 503 || status === 429) return 'capacity_unavailable';
  if (status >= 500 && status < 600) return 'http_5xx';
  const msg = String(error?.message || error || '');
  const code = String(error?.code || '');
  if (error?.name === 'TimeoutError' || /timed out|timeout/i.test(msg)) return 'timeout';
  if (/capacity_unavailable|overloaded|503/i.test(msg)) return 'capacity_unavailable';
  if (/ECONNRESET|EPIPE|socket hang up|premature close|UND_ERR_|fetch failed/i.test(`${code} ${msg}`)) return 'network_reset';
  return 'error';
}

function applySafeMaxTokensGuardrail(request, options, context) {
  if (request.max_tokens !== undefined || request.max_completion_tokens !== undefined) {
    return;
  }
  const kwargs = request.chat_template_kwargs || {};
  const thinkingOff = options?.thinking === 'off'
    || kwargs.enable_thinking === false
    || kwargs.thinking === false
    || ['off', 'none'].includes(request.reasoning_effort ?? kwargs.reasoning_effort);
  const isThinkingOrXhigh = !thinkingOff && (
    options?.thinking === 'on'
    || Boolean(request.reasoning_effort)
    || Boolean(kwargs.reasoning_effort)
    || kwargs.enable_thinking === true
    || options?.effort === 'xhigh'
    || options?.thinkingFormat === 'qwen4'
    || options?.thinkingFormat === 'muse_glimmer'
  );
  let ceiling = isThinkingOrXhigh ? 32768 : 16384;
  const maxModelLen = Number(context?.snapshot?.context ?? context?.maxModelLen ?? 0);
  let maxAllowed = Infinity;
  if (Number.isFinite(maxModelLen) && maxModelLen > 1024) {
    let promptChars = 0;
    try { promptChars += JSON.stringify(request.messages || []).length; } catch {}
    try { if (request.tools) promptChars += JSON.stringify(request.tools).length; } catch {}
    const estimatedPromptTokens = Math.ceil(promptChars / 3) + 256;
    maxAllowed = Math.max(512, maxModelLen - estimatedPromptTokens - 64);
    ceiling = Math.min(ceiling, maxAllowed);
  }
  if (Number.isFinite(request.thinking_token_budget) && request.thinking_token_budget > 0) {
    if (Number.isFinite(maxAllowed) && request.thinking_token_budget > maxAllowed - 256) {
      request.thinking_token_budget = Math.max(128, Math.floor(maxAllowed - 256));
    }
    if (ceiling <= request.thinking_token_budget) {
      ceiling = Math.min(request.thinking_token_budget + 1024, maxAllowed);
    }
  }
  request.max_tokens = Math.max(256, Math.floor(Math.min(ceiling, maxAllowed)));
}

export function createSseAssembler(fallbackModel = '') {
  let id = '';
  let model = fallbackModel || '';
  let created = Math.floor(Date.now() / 1000);
  let systemFingerprint;
  let usage = null;
  let streamError = null;
  let tokenChunks = 0;
  const choicesMap = new Map();

  const getChoice = idx => {
    let c = choicesMap.get(idx);
    if (!c) {
      c = {
        index: idx,
        role: 'assistant',
        contentParts: [],
        reasoningContentParts: [],
        reasoningParts: [],
        hasReasoningContent: false,
        hasReasoning: false,
        toolCalls: new Map(),
        finishReason: null,
      };
      choicesMap.set(idx, c);
    }
    return c;
  };

  return {
    push(chunkObj) {
      if (!chunkObj || typeof chunkObj !== 'object') return false;
      if (chunkObj.error !== undefined && chunkObj.error !== null) {
        streamError = chunkObj.error;
        return true;
      }
      let progressed = false;
      if (chunkObj.id) id = chunkObj.id;
      if (chunkObj.model) model = chunkObj.model;
      if (Number.isFinite(chunkObj.created)) created = chunkObj.created;
      if (chunkObj.system_fingerprint !== undefined) systemFingerprint = chunkObj.system_fingerprint;
      if (chunkObj.usage && typeof chunkObj.usage === 'object') {
        usage = chunkObj.usage;
        progressed = true;
      }
      if (!Array.isArray(chunkObj.choices)) return progressed;
      for (const ch of chunkObj.choices) {
        if (!ch || typeof ch !== 'object') continue;
        const idx = Number.isInteger(ch.index) ? ch.index : 0;
        const target = getChoice(idx);
        if (ch.finish_reason !== undefined && ch.finish_reason !== null) {
          target.finishReason = ch.finish_reason;
          progressed = true;
        }
        const delta = ch.delta || ch.message || {};
        if (typeof delta.role === 'string' && delta.role) target.role = delta.role;
        if (typeof delta.content === 'string' && delta.content.length > 0) {
          target.contentParts.push(delta.content);
          tokenChunks += 1;
          progressed = true;
        }
        if (typeof delta.reasoning_content === 'string' && delta.reasoning_content.length > 0) {
          target.hasReasoningContent = true;
          target.reasoningContentParts.push(delta.reasoning_content);
          tokenChunks += 1;
          progressed = true;
        }
        if (typeof delta.reasoning === 'string' && delta.reasoning.length > 0) {
          target.hasReasoning = true;
          target.reasoningParts.push(delta.reasoning);
          if (!delta.reasoning_content) tokenChunks += 1;
          progressed = true;
        }
        if (Array.isArray(delta.tool_calls)) {
          for (const tc of delta.tool_calls) {
            if (!tc || typeof tc !== 'object') continue;
            const tcIdx = Number.isInteger(tc.index) ? tc.index : target.toolCalls.size;
            let entry = target.toolCalls.get(tcIdx);
            if (!entry) {
              entry = {id: '', type: 'function', name: '', argsParts: []};
              target.toolCalls.set(tcIdx, entry);
            }
            if (typeof tc.id === 'string' && tc.id) entry.id = tc.id;
            if (typeof tc.type === 'string' && tc.type) entry.type = tc.type;
            if (tc.function && typeof tc.function === 'object') {
              if (typeof tc.function.name === 'string' && tc.function.name) {
                entry.name += tc.function.name;
                progressed = true;
              }
              if (typeof tc.function.arguments === 'string' && tc.function.arguments.length > 0) {
                entry.argsParts.push(tc.function.arguments);
                tokenChunks += 1;
                progressed = true;
              }
            }
          }
        }
      }
      return progressed;
    },
    get liveTokens() {
      return Number.isFinite(usage?.completion_tokens) ? usage.completion_tokens : tokenChunks;
    },
    get usage() {
      return usage;
    },
    get error() {
      return streamError;
    },
    finalize() {
      if (choicesMap.size === 0) getChoice(0);
      const choices = [...choicesMap.keys()].sort((a, b) => a - b).map(idx => {
        const c = choicesMap.get(idx);
        const content = c.contentParts.join('');
        const message = {
          role: c.role || 'assistant',
          content: c.toolCalls.size > 0 && content === '' ? null : content,
        };
        if (c.hasReasoningContent) {
          message.reasoning_content = c.reasoningContentParts.join('');
        }
        if (c.hasReasoning) {
          message.reasoning = c.reasoningParts.join('');
        }
        if (c.toolCalls.size > 0) {
          message.tool_calls = [...c.toolCalls.keys()].sort((a, b) => a - b).map(tcIdx => {
            const tc = c.toolCalls.get(tcIdx);
            return {
              id: tc.id || `call_${tcIdx}`,
              type: tc.type || 'function',
              function: {
                name: tc.name,
                arguments: tc.argsParts.join(''),
              },
            };
          });
        }
        return {
          index: c.index,
          message,
          finish_reason: c.finishReason ?? (c.toolCalls.size > 0 ? 'tool_calls' : 'stop'),
        };
      });
      const out = {
        id: id || `chatcmpl-${crypto.randomUUID().slice(0, 12)}`,
        object: 'chat.completion',
        created,
        model,
        choices,
      };
      if (systemFingerprint !== undefined) out.system_fingerprint = systemFingerprint;
      if (usage) out.usage = usage;
      return out;
    },
  };
}

function capAuditValue(value, maxBytes) {
  if (value === undefined || value === null) return {value, truncated: false};
  let encoded;
  try {
    encoded = JSON.stringify(value);
  } catch {
    return {value: String(value).slice(0, maxBytes), truncated: true};
  }
  if (Buffer.byteLength(encoded, 'utf8') <= maxBytes) {
    return {value, truncated: false};
  }
  const snippet = encoded.slice(0, Math.max(512, Math.floor(maxBytes / 2)));
  return {
    value: {
      truncated: true,
      bytes: Buffer.byteLength(encoded, 'utf8'),
      preview: snippet,
      ...(value?.usage ? {usage: value.usage} : {}),
      ...(value?.error ? {error: value.error} : {}),
    },
    truncated: true,
  };
}

function buildSseFeedParser(onDataJson) {
  const decoder = new TextDecoder();
  let buf = '';
  const processLine = rawLine => {
    const line = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine;
    if (!line.startsWith('data:')) return;
    const payload = line.slice(5).trim();
    if (!payload || payload === '[DONE]') return;
    try {
      const parsed = JSON.parse(payload);
      onDataJson(parsed);
    } catch {
      // Ignore partial/malformed SSE comment/heartbeat frames cleanly.
    }
  };
  return {
    pushChunk(chunk) {
      buf += typeof chunk === 'string' ? chunk : decoder.decode(chunk, {stream: true});
      let nl;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl);
        buf = buf.slice(nl + 1);
        processLine(line);
      }
    },
    flush() {
      buf += decoder.decode();
      if (buf.length > 0) {
        for (const line of buf.split('\n')) processLine(line);
        buf = '';
      }
    },
  };
}

export class BenchLocalProxy {
  constructor({
    fetchImpl = null,
    streamIdleTimeoutMs = Number(process.env.SM75_BENCH_STREAM_IDLE_MS) || DEFAULT_STREAM_IDLE_MS,
    heartbeatIntervalMs = DEFAULT_HEARTBEAT_MS,
    maxAuditBytes = DEFAULT_MAX_AUDIT_BYTES,
    maxRequestsPerScenario = DEFAULT_MAX_REQUESTS_PER_SCENARIO,
  } = {}) {
    this.leases = new Map();
    this.runs = new Map();
    this.fetch = fetchImpl;
    this.streamIdleTimeoutMs = Math.max(1000, streamIdleTimeoutMs);
    this.heartbeatIntervalMs = Math.max(500, heartbeatIntervalMs);
    this.maxAuditBytes = Math.max(4096, maxAuditBytes);
    this.maxRequestsPerScenario = Math.max(1, maxRequestsPerScenario);
  }

  static tuneServer(server) {
    return tuneHttpServer(server);
  }

  registerRun({runId, secret, packsById, options, context, onAudit = () => {}, onHeartbeat = null}) {
    this.runs.set(runId, {
      runId,
      secret,
      packsById,
      options,
      context,
      onAudit,
      onHeartbeat,
      requests: new Set(),
      scenarioCounts: new Map(),
      expires: Date.now() + RUN_HARD_CAP_MS,
    });
  }

  allocate({runId, pack, scenarioId, options, context, onAudit = () => {}, onHeartbeat = null}) {
    const token = crypto.randomBytes(32).toString('base64url');
    this.leases.set(token, {
      runId,
      pack,
      scenarioId,
      options,
      context,
      onAudit,
      onHeartbeat,
      requests: new Set(),
      count: 0,
      expires: Date.now() + RUN_HARD_CAP_MS,
      isRunScoped: false,
    });
    return token;
  }

  resolveLease(token) {
    const direct = this.leases.get(token);
    if (direct && direct.expires >= Date.now()) return direct;
    return verifyScopedToken(token, this.runs);
  }

  revoke(token) {
    const lease = this.leases.get(token);
    if (lease) {
      for (const abort of lease.requests) abort.abort();
    }
    this.leases.delete(token);
  }

  revokeRun(id) {
    const run = this.runs.get(id);
    if (run) {
      for (const abort of run.requests) abort.abort();
      this.runs.delete(id);
    }
    for (const [token, lease] of this.leases) {
      if (lease.runId === id) this.revoke(token);
    }
  }

  async handle(req, res) {
    const url = new URL(req.url, 'http://localhost');
    if (!url.pathname.startsWith('/benchlocal-inference/')) return false;
    const json = (code, value) => {
      if (!res.destroyed && !res.writableEnded) {
        res.writeHead(code, {'Content-Type': 'application/json', 'Cache-Control': 'no-store'});
        res.end(JSON.stringify(value));
      }
    };
    const token = String(req.headers.authorization || '').replace(/^Bearer\s+/i, '').trim();
    const lease = this.resolveLease(token);
    if (!lease || lease.expires < Date.now()) {
      json(401, {error: '评测授权已失效'});
      return true;
    }
    const {context} = lease;
    if (context.isCurrent && !context.isCurrent()) {
      this.revokeRun(lease.runId);
      json(409, {error: '运行模型已变化'});
      return true;
    }
    if (req.method === 'GET' && url.pathname === PREFIX + '/models') {
      json(200, {object: 'list', data: [{id: context.model, object: 'model'}]});
      return true;
    }
    if (req.method !== 'POST' || url.pathname !== PREFIX + '/chat/completions' || url.search) {
      json(404, {error: 'Unsupported test endpoint'});
      return true;
    }

    const started = Date.now();
    const clientAbort = new AbortController();
    let clientDisconnected = false;
    lease.requests.add(clientAbort);
    res.once('close', () => {
      if (!res.writableEnded) {
        clientDisconnected = true;
        clientAbort.abort(Object.assign(Error('Downstream client closed'), {name: 'AbortError'}));
      }
    });

    const scenarioKey = `${lease.pack.id}/${lease.scenarioId}`;
    let request = null;
    let status = 0;
    let attempts = 0;
    let ttftMs = null;
    let assembledResponse = null;
    let errorKind = null;
    let idleTimedOut = false;

    try {
      if (lease.isRunScoped) {
        const nextCount = (lease.scenarioCounts.get(scenarioKey) || 0) + 1;
        lease.scenarioCounts.set(scenarioKey, nextCount);
        if (nextCount > 1000) throw Error('本题模型请求次数超限');
      } else {
        if (++lease.count > 1000) throw Error('本题模型请求次数超限');
      }

      const parts = [];
      let bytes = 0;
      for await (const part of req) {
        bytes += part.length;
        if (bytes > 8 * 1024 * 1024) throw Error('评测请求过大');
        parts.push(part);
      }
      const payload = JSON.parse(Buffer.concat(parts).toString('utf8'));
      if (!Array.isArray(payload.messages)) throw Error('评测请求缺少消息');

      request = applyGeneration(payload, lease.pack, lease.options);
      request.model = context.model;
      applySafeMaxTokensGuardrail(request, lease.options, context);

      const clientWantsStream = Boolean(request.stream);
      const upstreamPayload = clientWantsStream
        ? request
        : {
            ...request,
            stream: true,
            stream_options: {
              ...(request.stream_options && typeof request.stream_options === 'object' ? request.stream_options : {}),
              include_usage: true,
            },
          };
      const upstreamBodyStr = JSON.stringify(upstreamPayload);
      const reqImpl = this.fetch || streamHttpRequest;
      const upstreamUrl = context.url.replace(/\/$/, '') + '/v1/chat/completions';
      const reqTimeoutSec = Number(lease.options?.generation?.request_timeout_seconds || 300);
      const hardCeilingMs = Math.max(30 * 60 * 1000, reqTimeoutSec * 6 * 1000);
      const idleWatchdogMs = this.streamIdleTimeoutMs;

      for (let attempt = 1; attempt <= MAX_TRANSIENT_ATTEMPTS; attempt += 1) {
        attempts = attempt;
        status = 0;
        idleTimedOut = false;
        const attemptAbort = new AbortController();
        const onClientAbort = () => attemptAbort.abort(clientAbort.signal.reason);
        if (clientAbort.signal.aborted) {
          throw clientAbort.signal.reason || Object.assign(Error('Aborted'), {name: 'AbortError'});
        }
        clientAbort.signal.addEventListener('abort', onClientAbort, {once: true});

        let idleTimer = null;
        const resetIdleTimer = () => {
          if (idleTimer) clearTimeout(idleTimer);
          idleTimer = setTimeout(() => {
            idleTimedOut = true;
            attemptAbort.abort(Object.assign(Error(`Model stream stalled for ${Math.round(idleWatchdogMs / 1000)}s`), {name: 'TimeoutError'}));
          }, idleWatchdogMs);
        };
        const ceilingTimer = setTimeout(() => {
          idleTimedOut = true;
          attemptAbort.abort(Object.assign(Error('Model request exceeded hard ceiling'), {name: 'TimeoutError'}));
        }, hardCeilingMs);

        resetIdleTimer();
        let lastHeartbeatAt = Date.now();
        const maybeEmitHeartbeat = liveTokens => {
          if (!lease.onHeartbeat) return;
          const now = Date.now();
          if (now - lastHeartbeatAt < this.heartbeatIntervalMs) return;
          lastHeartbeatAt = now;
          try {
            lease.onHeartbeat({
              runId: lease.runId,
              suiteId: lease.pack.id,
              scenarioId: lease.scenarioId,
              liveTokens,
              elapsedMs: now - started,
              ttftMs,
            });
          } catch {}
        };

        try {
          const response = await reqImpl(upstreamUrl, {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              Authorization: 'Bearer ' + context.engineKey,
            },
            body: upstreamBodyStr,
            signal: attemptAbort.signal,
          });
          status = response.status;
          const ct = String(response.headers.get('content-type') || 'application/json').toLowerCase();

          // Transient upstream status before headers sent to downstream client -> retry!
          if (RETRYABLE_HTTP_STATUSES.has(status) && !res.headersSent) {
            const errChunks = [];
            let errBytes = 0;
            if (response.body) {
              for await (const chunk of response.body) {
                resetIdleTimer();
                if (errBytes < 64 * 1024) {
                  errChunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
                  errBytes += chunk.length;
                }
              }
            }
            const errText = Buffer.concat(errChunks).toString('utf8');
            if (attempt < MAX_TRANSIENT_ATTEMPTS) {
              const retryAfter = parseRetryAfterMs(response.headers.get('retry-after'));
              const jitter = Math.floor(Math.random() * 400);
              const backoff = retryAfter ?? (500 * (2 ** (attempt - 1)) + jitter);
              clearTimeout(idleTimer);
              clearTimeout(ceilingTimer);
              clientAbort.signal.removeEventListener('abort', onClientAbort);
              await sleepWithSignal(backoff, clientAbort.signal);
              continue;
            }
            try { assembledResponse = JSON.parse(errText); } catch { assembledResponse = {error: {message: errText || `HTTP ${status}`}}; }
            errorKind = classifyErrorKind({status, error: null, idleTimedOut: false, clientAborted: false});
            json(status, assembledResponse);
            break;
          }

          // Non-2xx deterministic status (400, 401, 404, 422, etc.) -> never retry; pass straight through.
          if (status < 200 || status >= 300) {
            const bodyChunks = [];
            let bodyBytes = 0;
            if (response.body) {
              for await (const chunk of response.body) {
                resetIdleTimer();
                const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
                if (bodyBytes < 2 * 1024 * 1024) {
                  bodyChunks.push(buf);
                  bodyBytes += buf.length;
                }
              }
            }
            const rawText = Buffer.concat(bodyChunks).toString('utf8');
            try { assembledResponse = JSON.parse(rawText); } catch { assembledResponse = {error: {message: rawText || `HTTP ${status}`}}; }
            errorKind = classifyErrorKind({status, error: null, idleTimedOut: false, clientAborted: false});
            if (!res.destroyed && !res.writableEnded) {
              res.writeHead(status, {'Content-Type': ct || 'application/json', 'Cache-Control': 'no-store'});
              res.end(rawText);
            }
            break;
          }

          // 2xx transparent streaming assembly for non-streaming pack clients!
          if (!clientWantsStream && ct.includes('text/event-stream')) {
            const assembler = createSseAssembler(context.model);
            const parser = buildSseFeedParser(chunkObj => {
              const progressed = assembler.push(chunkObj);
              if (progressed && ttftMs === null) {
                ttftMs = Date.now() - started;
              }
              maybeEmitHeartbeat(assembler.liveTokens);
            });
            if (response.body) {
              for await (const chunk of response.body) {
                resetIdleTimer();
                parser.pushChunk(chunk);
                maybeEmitHeartbeat(assembler.liveTokens);
              }
            }
            parser.flush();
            if (assembler.error) {
              const errObj = typeof assembler.error === 'object'
                ? assembler.error
                : {message: String(assembler.error)};
              const rawCode = Number(errObj.status ?? errObj.code ?? errObj.http_status ?? 0);
              const errStatus = Number.isInteger(rawCode) && rawCode >= 400 && rawCode <= 599 ? rawCode : 502;
              const errMsg = String(errObj.message || (typeof assembler.error === 'string' ? assembler.error : 'Upstream SSE stream error'));
              if (RETRYABLE_HTTP_STATUSES.has(errStatus) && !res.headersSent && attempt < MAX_TRANSIENT_ATTEMPTS) {
                const jitter = Math.floor(Math.random() * 400);
                const backoff = 500 * (2 ** (attempt - 1)) + jitter;
                clearTimeout(idleTimer);
                clearTimeout(ceilingTimer);
                clientAbort.signal.removeEventListener('abort', onClientAbort);
                await sleepWithSignal(backoff, clientAbort.signal);
                continue;
              }
              status = errStatus;
              assembledResponse = {error: errObj};
              errorKind = classifyErrorKind({
                status: errStatus,
                error: new Error(errMsg),
                idleTimedOut: false,
                clientAborted: false,
              });
              json(errStatus, assembledResponse);
              break;
            }
            assembledResponse = assembler.finalize();
            if (lease.onHeartbeat && assembler.liveTokens > 0) {
              try {
                lease.onHeartbeat({
                  runId: lease.runId,
                  suiteId: lease.pack.id,
                  scenarioId: lease.scenarioId,
                  liveTokens: assembler.liveTokens,
                  elapsedMs: Date.now() - started,
                  ttftMs,
                });
              } catch {}
            }
            json(200, assembledResponse);
            break;
          }

          // 2xx non-SSE JSON response (e.g. mock or server ignoring stream=true) for non-streaming client.
          if (!clientWantsStream) {
            const bodyChunks = [];
            let bodyBytes = 0;
            if (response.body) {
              for await (const chunk of response.body) {
                resetIdleTimer();
                if (ttftMs === null) ttftMs = Date.now() - started;
                const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
                bodyBytes += buf.length;
                if (bodyBytes <= 16 * 1024 * 1024) bodyChunks.push(buf);
              }
            }
            const rawText = Buffer.concat(bodyChunks).toString('utf8');
            try { assembledResponse = JSON.parse(rawText); } catch { assembledResponse = {raw: rawText.slice(0, 4096)}; }
            if (!res.destroyed && !res.writableEnded) {
              res.writeHead(status, {'Content-Type': ct || 'application/json', 'Cache-Control': 'no-store'});
              res.end(rawText);
            }
            break;
          }

          // 2xx pass-through streaming when downstream client explicitly requested `stream: true`.
          const assembler = createSseAssembler(context.model);
          const parser = ct.includes('text/event-stream')
            ? buildSseFeedParser(chunkObj => {
                const progressed = assembler.push(chunkObj);
                if (progressed && ttftMs === null) ttftMs = Date.now() - started;
                maybeEmitHeartbeat(assembler.liveTokens);
              })
            : null;
          res.writeHead(status, {'Content-Type': ct || 'text/event-stream', 'Cache-Control': 'no-store'});
          if (response.body) {
            for await (const chunk of response.body) {
              resetIdleTimer();
              if (parser) parser.pushChunk(chunk);
              else if (ttftMs === null) ttftMs = Date.now() - started;
              if (!res.destroyed) res.write(chunk);
            }
          }
          if (parser) {
            parser.flush();
            if (assembler.error) {
              const errObj = typeof assembler.error === 'object'
                ? assembler.error
                : {message: String(assembler.error)};
              const rawCode = Number(errObj.status ?? errObj.code ?? errObj.http_status ?? 0);
              const errStatus = Number.isInteger(rawCode) && rawCode >= 400 && rawCode <= 599 ? rawCode : 502;
              status = errStatus;
              assembledResponse = {error: errObj};
              errorKind = classifyErrorKind({
                status: errStatus,
                error: new Error(String(errObj.message || 'Upstream SSE stream error')),
                idleTimedOut: false,
                clientAborted: false,
              });
            } else {
              assembledResponse = assembler.finalize();
            }
          }
          if (!res.destroyed && !res.writableEnded) res.end();
          break;
        } catch (err) {
          clearTimeout(idleTimer);
          clearTimeout(ceilingTimer);
          clientAbort.signal.removeEventListener('abort', onClientAbort);

          const isRetryableNet = !clientDisconnected
            && !clientAbort.signal.aborted
            && !idleTimedOut
            && !res.headersSent
            && RETRYABLE_ERROR_RE.test(`${err?.code || ''} ${err?.message || ''}`);
          if (isRetryableNet && attempt < MAX_TRANSIENT_ATTEMPTS) {
            const jitter = Math.floor(Math.random() * 400);
            const backoff = 500 * (2 ** (attempt - 1)) + jitter;
            await sleepWithSignal(backoff, clientAbort.signal);
            continue;
          }
          throw err;
        } finally {
          clearTimeout(idleTimer);
          clearTimeout(ceilingTimer);
          clientAbort.signal.removeEventListener('abort', onClientAbort);
        }
      }
    } catch (error) {
      errorKind = classifyErrorKind({
        status: status >= 400 ? status : 0,
        error,
        idleTimedOut,
        clientAborted: clientDisconnected || clientAbort.signal.aborted,
      });
      if (idleTimedOut) status = 504;
      else if (clientDisconnected || clientAbort.signal.aborted) status = status >= 400 ? status : 499;
      else status = status >= 400 ? status : 502;
      const errMsg = error instanceof Error ? error.message : String(error || 'Upstream model request failed');
      if (!res.headersSent) {
        json(status === 499 ? 504 : status, {error: {message: errMsg, type: errorKind}});
      } else if (!res.destroyed) {
        res.destroy();
      }
      assembledResponse ||= {error: {message: errMsg, type: errorKind}};
    } finally {
      lease.requests.delete(clientAbort);
      const reqCap = capAuditValue(
        request ? {messages: request.messages, tools: request.tools} : undefined,
        this.maxAuditBytes,
      );
      const respCap = capAuditValue(assembledResponse, this.maxAuditBytes);
      const audit = {
        scenarioId: lease.scenarioId,
        suiteId: lease.pack.id,
        started,
        durationMs: Date.now() - started,
        ttftMs,
        attempts,
        status,
        ...(errorKind ? {errorKind} : {}),
        settings: requestSettings(request || {}),
        request: reqCap.value,
        response: respCap.value,
        truncated: reqCap.truncated || respCap.truncated,
        usage: assembledResponse?.usage ?? null,
      };
      try {
        lease.onAudit(redactBenchLocal(audit, [token, context.engineKey]));
      } catch {}
    }
    return true;
  }
}
