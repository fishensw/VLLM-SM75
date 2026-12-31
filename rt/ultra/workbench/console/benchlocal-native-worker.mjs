import fs from 'node:fs';
import path from 'node:path';
import http from 'node:http';
import {createRequire} from 'node:module';
import {pathToFileURL, fileURLToPath} from 'node:url';
import {redactBenchLocal, DEFAULT_REQUEST_TIMEOUT_SECONDS} from './benchlocal-contract.mjs';
import {createScopedToken, redactScopedTokens, tuneHttpServer} from './benchlocal-proxy.mjs';

const require = createRequire(import.meta.url);
const runtime = path.resolve(
  process.env.SM75_BENCHLOCAL_RUNTIME || path.join(path.dirname(fileURLToPath(import.meta.url)), '../benchlocal-native'),
);
const key = process.env.SM75_BENCH_VERIFIER_KEY || '';
const credentials = [key];
const abort = new AbortController();
const waiting = new Map();
let seq = 0;

const loopbackAgent = new http.Agent({keepAlive: false});

const emit = message => new Promise((resolve, reject) => {
  const cleaned = redactBenchLocal(message, credentials);
  const value = {source: 'sm75-benchlocal-native', ...cleaned};
  if (!process.send) {
    process.stdout.write(redactScopedTokens(JSON.stringify(value)) + '\n');
    resolve();
  } else {
    process.send(value, error => (error ? reject(error) : resolve()));
  }
});

// Fallback legacy IPC lease only when tokenSecret wasn't provided by parent.
async function legacyLease(packId, scenarioId) {
  const rpcId = String(++seq);
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      waiting.delete(rpcId);
      reject(Error('评测授权分配超时'));
    }, 10_000);
    waiting.set(rpcId, {
      resolve: value => {
        clearTimeout(timer);
        resolve(value);
      },
      reject: error => {
        clearTimeout(timer);
        reject(error);
      },
    });
    process.send({source: 'sm75-benchlocal-native', kind: 'lease', rpcId, packId, scenarioId});
  });
}

process.on('message', message => {
  if (message?.source !== 'sm75-benchlocal-parent' || message.kind !== 'lease') return;
  const pending = waiting.get(message.rpcId);
  if (!pending) return;
  waiting.delete(message.rpcId);
  if (message.error) pending.reject(Error(message.error));
  else {
    credentials.push(message.token);
    pending.resolve(message.token);
  }
});

for (const signal of ['SIGTERM', 'SIGINT']) {
  process.on(signal, () => abort.abort(Object.assign(Error('评测已取消'), {name: 'AbortError'})));
}

/**
 * Node `node:http` fetch adapter for ALL loopback calls (`proxyLocal`, `gatewayOrigins`,
 * and `builtinVerifier`). Eliminates Node 24 Undici's hardcoded 300s `headersTimeout` trap
 * AND disables keep-alive pooling to prevent loopback `ECONNRESET` races.
 */
async function loopbackHttpFetch(input, init = {}) {
  const request = input instanceof Request ? input : new Request(input, init);
  const url = new URL(request.url);
  if (url.protocol !== 'http:' || (url.hostname !== '127.0.0.1' && url.hostname !== 'localhost')) {
    throw new Error(`loopbackHttpFetch only supports loopback HTTP URLs: ${url.origin}`);
  }
  const headers = Object.fromEntries(request.headers.entries());
  const method = request.method || 'GET';
  let bodyBuf = null;
  if (method !== 'GET' && method !== 'HEAD') {
    if (init && init.body !== undefined && init.body !== null) {
      if (Buffer.isBuffer(init.body)) bodyBuf = init.body;
      else if (typeof init.body === 'string') bodyBuf = Buffer.from(init.body, 'utf8');
      else if (init.body instanceof Uint8Array) bodyBuf = Buffer.from(init.body);
      else bodyBuf = Buffer.from(await request.arrayBuffer());
    } else if (request.body) {
      bodyBuf = Buffer.from(await request.arrayBuffer());
    }
  }
  if (bodyBuf && headers['content-length'] == null && headers['Content-Length'] == null) {
    headers['content-length'] = String(bodyBuf.length);
  }
  const signal = init?.signal || request.signal || null;

  return new Promise((resolve, reject) => {
    let settled = false;
    const finish = (fn, val) => {
      if (settled) return;
      settled = true;
      if (signal) signal.removeEventListener('abort', onAbort);
      fn(val);
    };
    const req = http.request({
      protocol: url.protocol,
      hostname: url.hostname,
      port: url.port || 80,
      path: url.pathname + url.search,
      method,
      headers,
      agent: loopbackAgent,
      timeout: 0,
    }, async res => {
      try {
        const chunks = [];
        let size = 0;
        for await (const chunk of res) {
          size += chunk.length;
          if (size > 32 * 1024 * 1024) {
            req.destroy(Error('Loopback HTTP response exceeded 32 MiB limit'));
            return;
          }
          chunks.push(chunk);
        }
        const data = chunks.length ? Buffer.concat(chunks, size) : null;
        const respHeaders = new Headers();
        for (const [k, v] of Object.entries(res.headers)) {
          if (v === undefined) continue;
          if (Array.isArray(v)) {
            for (const item of v) respHeaders.append(k, item);
          } else {
            respHeaders.set(k, String(v));
          }
        }
        const status = res.statusCode || 502;
        const noBodyStatus = status === 204 || status === 205 || status === 304;
        finish(resolve, new Response(noBodyStatus ? null : data, {
          status,
          statusText: res.statusMessage || '',
          headers: respHeaders,
        }));
      } catch (err) {
        finish(reject, err);
      }
    });

    const onAbort = () => {
      const reason = signal.reason instanceof Error
        ? signal.reason
        : Object.assign(Error('The operation was aborted.'), {name: 'AbortError'});
      req.destroy(reason);
      finish(reject, reason);
    };
    if (signal) {
      if (signal.aborted) {
        onAbort();
        return;
      }
      signal.addEventListener('abort', onAbort, {once: true});
    }
    req.on('error', err => finish(reject, err));
    if (bodyBuf) req.write(bodyBuf);
    req.end();
  });
}

function classifyScenarioErrorKind(error, verifierError, aborted) {
  if (aborted) return 'cancelled';
  if (verifierError) return 'verifier_crash';
  const msg = String(error?.message || error || '');
  const code = String(error?.code || '');
  if (error?.name === 'TimeoutError' || /timed out|timeout|aborted due to timeout/i.test(msg)) return 'timeout';
  if (/503|429|capacity_unavailable|overloaded/i.test(msg)) return 'capacity_unavailable';
  if (/verifier|执行环境|sandbox/i.test(msg)) return 'verifier_crash';
  if (/ECONNRESET|EPIPE|ECONNREFUSED|socket hang up|fetch failed|UND_ERR_/i.test(`${code} ${msg}`)) return 'network_reset';
  if (/\b50[0234]\b|HTTP 5\d\d/i.test(msg)) return 'http_5xx';
  return 'error';
}

async function builtinVerifier() {
  const {verifyAnswer} = await import(pathToFileURL(path.join(runtime, 'packs/structoutput-15/verification/core.mjs')));
  const server = http.createServer(async (req, res) => {
    const reply = (code, value) => {
      res.writeHead(code, {'Content-Type': 'application/json'});
      res.end(JSON.stringify(value));
    };
    try {
      if (req.method === 'GET' && req.url === '/health') return reply(200, {ok: true});
      if (req.method !== 'POST' || req.url !== '/verify-answer') return reply(404, {});
      let size = 0;
      const chunks = [];
      for await (const chunk of req) {
        size += chunk.length;
        if (size > 2 * 1024 * 1024) return reply(413, {});
        chunks.push(chunk);
      }
      const value = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      if (typeof value.scenarioId !== 'string' || typeof value.answer !== 'string') return reply(400, {});
      reply(200, await verifyAnswer(value.scenarioId, value.answer));
    } catch (error) {
      reply(400, {error: error.message});
    }
  });
  tuneHttpServer(server);
  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', resolve);
  });
  return {
    url: 'http://127.0.0.1:' + server.address().port,
    close: () => new Promise(resolve => {
      server.closeAllConnections?.();
      server.close(resolve);
    }),
  };
}

async function main() {
  const job = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
  const catalog = JSON.parse(fs.readFileSync(path.join(runtime, 'catalog.json'), 'utf8'));
  const originalFetch = globalThis.fetch;
  const gatewayOrigins = new Set(
    Object.values(job.verifiers || {})
      .filter(v => typeof v === 'string' && v.startsWith('http'))
      .map(value => new URL(value).origin),
  );
  let verifierError = null;

  globalThis.fetch = async (input, init = {}) => {
    const rawUrl = input instanceof Request ? input.url : String(input);
    const url = new URL(rawUrl);
    const isLoopback = url.protocol === 'http:' && (url.hostname === '127.0.0.1' || url.hostname === 'localhost');

    if (gatewayOrigins.has(url.origin)) {
      const headers = new Headers(init.headers || (input instanceof Request ? input.headers : undefined));
      headers.set('Authorization', 'Bearer ' + key);
      const nextInit = {...init, headers};
      try {
        const response = await loopbackHttpFetch(input, nextInit);
        if (!response.ok) {
          const detail = await response.clone().json().catch(() => null);
          verifierError = '受管验证环境返回 ' + response.status + (detail?.error ? ' ' + String(detail.error).slice(0, 200) : '');
        }
        return response;
      } catch (error) {
        if (!abort.signal.aborted) verifierError = '受管验证环境连接失败: ' + (error?.message || String(error));
        throw error;
      }
    }

    // Route ALL loopback inference (`proxyLocal`) and builtin verifier calls through `node:http`
    // so Node 24 Undici's 300s `headersTimeout` can NEVER kill long generations!
    if (isLoopback) {
      return loopbackHttpFetch(input, init);
    }

    return originalFetch(input, init);
  };

  let builtin;
  try {
    for (const id of job.selection) {
      if (abort.signal.aborted) break;
      const meta = catalog.packs.find(x => x.id === id);
      if (!meta) {
        await emit({
          kind: 'suite-result',
          packId: id,
          summary: null,
          complete: false,
          error: '题包不存在',
          errorKind: 'error',
        });
        continue;
      }

      const skipSet = new Set(Array.isArray(job.skipCases?.[id]) ? job.skipCases[id] : []);
      const priorList = Array.isArray(job.priorResults?.[id]) ? job.priorResults[id] : [];
      const priorById = new Map(priorList.map(r => [r.scenarioId, r]));

      const managed = job.verifierMode === 'ondemand' && ['bugfind-15', 'cli-40', 'hermesagent-20'].includes(id);
      let verifier = job.verifiers?.[id];
      let session = null;
      let preparedVerifier = false;
      const freshResults = [];

      await emit({kind: 'suite-started', packId: id, skippedCount: skipSet.size});

      // Strict per-suite isolation: a failure in `prepare`, `pack.prepare`, `scoreModelResults`,
      // or `release` records this suite's error and ALWAYS continues to the next suite!
      try {
        const pack = require(path.join(runtime, 'packs', id, 'dist/benchlocal/index.js')).default;
        const provider = ['cli-40', 'hermesagent-20'].includes(id) ? 'custom' : 'llamacpp';
        const model = {id: 'current', label: job.model.name, provider, model: job.model.id};
        if (id === 'structoutput-15') {
          builtin ||= await builtinVerifier();
          verifier = builtin.url;
        }
        const context = {
          providers: [{id: provider, enabled: true, baseUrl: job.proxyLocal}],
          secrets: [{providerId: provider, value: ''}],
          models: [model],
          inferenceEndpoints: [{
            modelId: 'current',
            status: 'running',
            baseUrl: job.proxyLocal,
            dockerBaseUrl: job.proxyDocker,
            authMode: 'bearer',
            apiKey: '',
            exposedModel: job.model.id,
          }],
          verifiers: verifier ? [{id: 'verifier', mode: 'managed', status: 'running', url: verifier}] : [],
        };

        const selectedScenarios = job.scenarioSelection?.[id];
        const targetScenarios = meta.scenarios.filter(x => !selectedScenarios || selectedScenarios.includes(x.id));
        const pendingScenarios = targetScenarios.filter(x => !skipSet.has(x.id));

        if (pendingScenarios.length > 0) {
          if (managed) {
            const response = await globalThis.fetch(verifier + '/prepare', {method: 'POST', signal: abort.signal});
            if (!response.ok) {
              let value;
              try { value = await response.json(); } catch {}
              throw Error(value?.error || '执行环境准备失败');
            }
            preparedVerifier = true;
          }
          session = await pack.prepare(context);

          const libraryGeneration = {
            request_timeout_seconds: DEFAULT_REQUEST_TIMEOUT_SECONDS,
            ...meta.samplingDefaults,
            ...job.options.generation,
          };
          if (id === 'hermesagent-20') {
            for (const k of ['top_k', 'min_p', 'repetition_penalty']) delete libraryGeneration[k];
          }

          for (const scenario of pendingScenarios) {
            if (abort.signal.aborted) break;
            verifierError = null;
            const started = Date.now();
            let result;
            try {
              const token = job.tokenSecret
                ? createScopedToken(job.tokenSecret, job.id, id, scenario.id)
                : await legacyLease(id, scenario.id);
              context.secrets[0].value = token;
              context.inferenceEndpoints[0].apiKey = token;
              await emit({kind: 'scenario-started', packId: id, scenarioId: scenario.id});

              result = await session.runScenario(
                {
                  model,
                  scenario,
                  runId: id === 'promptauthority-15' ? job.fixtureId : job.id,
                  generation: libraryGeneration,
                  abortSignal: abort.signal,
                },
                event => emit({kind: 'progress', packId: id, scenarioId: scenario.id, event}).catch(() => {}),
              );
            } catch (error) {
              const errKind = classifyScenarioErrorKind(error, verifierError, abort.signal.aborted);
              result = {
                scenarioId: scenario.id,
                status: abort.signal.aborted ? 'cancelled' : 'error',
                score: null,
                errorKind: errKind,
                summary: error instanceof Error ? error.message : String(error || 'Scenario failed'),
              };
            }

            result = {
              ...result,
              scoringScore: result.score,
              scenarioId: scenario.id,
              durationMs: Date.now() - started,
              requestTimeoutSeconds: libraryGeneration.request_timeout_seconds,
            };
            if (verifierError && !abort.signal.aborted) {
              result = {
                ...result,
                status: 'error',
                errorKind: result.errorKind || 'verifier_crash',
                summary: verifierError,
              };
            }
            if (abort.signal.aborted) {
              result = {...result, status: 'cancelled', score: null, errorKind: 'cancelled'};
            }
            freshResults.push(result);
            await emit({kind: 'scenario-result', packId: id, result});
          }
        }

        // Combine skipped prior results + freshly executed results in canonical scenario order.
        const freshById = new Map(freshResults.map(r => [r.scenarioId, r]));
        const combinedResults = [];
        for (const sc of meta.scenarios) {
          if (freshById.has(sc.id)) combinedResults.push(freshById.get(sc.id));
          else if (skipSet.has(sc.id) && priorById.has(sc.id)) combinedResults.push(priorById.get(sc.id));
        }

        const complete = combinedResults.length === meta.scenarioCount
          && combinedResults.every(x => x.status !== 'cancelled' && x.status !== 'error' && Number.isFinite(x.score));
        let summary = null;
        if (complete) {
          try {
            summary = await pack.scoreModelResults(combinedResults);
          } catch (scoreErr) {
            const finiteScores = combinedResults.map(r => Number(r.score)).filter(Number.isFinite);
            const avg = finiteScores.length
              ? Math.round((finiteScores.reduce((a, b) => a + b, 0) / finiteScores.length) * 100) / 100
              : null;
            summary = {totalScore: avg, scoreFallbackError: scoreErr instanceof Error ? scoreErr.message : String(scoreErr)};
          }
        }
        await emit({kind: 'suite-result', packId: id, summary, complete});
      } catch (suiteErr) {
        const errKind = classifyScenarioErrorKind(suiteErr, verifierError, abort.signal.aborted);
        await emit({
          kind: 'suite-result',
          packId: id,
          summary: null,
          complete: false,
          error: suiteErr instanceof Error ? suiteErr.message : String(suiteErr || 'Suite execution failed'),
          errorKind: errKind,
        });
      } finally {
        try { await session?.dispose?.(); } catch {}
        if (managed && preparedVerifier && verifier) {
          try {
            await globalThis.fetch(verifier + '/release', {
              method: 'POST',
              signal: AbortSignal.timeout(20_000),
            });
          } catch {
            // Do NOT abort subsequent suites if release reports a transient error.
          }
        }
      }
    }
    await emit({kind: 'finished', cancelled: abort.signal.aborted});
  } finally {
    if (builtin) await builtin.close().catch(() => {});
    globalThis.fetch = originalFetch;
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main()
    .catch(error => emit({kind: 'error', message: error?.message || String(error)}))
    .finally(() => { if (process.connected) process.disconnect(); });
}
