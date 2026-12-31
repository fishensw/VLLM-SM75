import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import os from 'node:os';
import {EventEmitter} from 'node:events';
import {fork} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {BenchLocalProxy, redactScopedTokens} from './benchlocal-proxy.mjs';
import {OnDemandVerifiers, EXECUTION_ROLES} from './benchlocal-ondemand.mjs';
import {
  REPORT_KIND,
  PROTOCOL,
  UUID,
  TERMINAL,
  normalizeOptions,
  normalizeRunName,
  portableReport,
  validateImportedReport,
  redactBenchLocal,
  digest,
  reportCsv,
  restorePackScores,
  packSuiteScore,
  packResultScore,
} from './benchlocal-contract.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const HARD_CAP_MS = 24 * 3600 * 1000;
const ZERO_PROGRESS_MS = 45 * 60 * 1000;
const SAFE_SEGMENT_RE = /^[A-Za-z0-9._-]{1,128}$/;

function sanitizeTraceSegment(value, label) {
  const s = String(value ?? '').trim();
  if (!SAFE_SEGMENT_RE.test(s) || s === '.' || s === '..') {
    throw Error(`无效的 ${label}`);
  }
  return s;
}

function stripHeavyCaseFields(result) {
  if (!result || typeof result !== 'object') return result;
  const {rawLog, requests, output, trace, evaluation, ...light} = result;
  void rawLog;
  void requests;
  void output;
  void trace;
  void evaluation;
  return light;
}

function buildLightRow(row) {
  return {
    ...row,
    events: undefined,
    suites: (row.suites || []).map(suite => ({
      ...suite,
      results: (suite.results || []).map(stripHeavyCaseFields),
    })),
  };
}

function computeSuiteScoresMap(row) {
  const packScores = {};
  const vals = [];
  for (const suite of row.suites || []) {
    const s = packSuiteScore(suite);
    if (Number.isFinite(s)) {
      packScores[suite.id] = s;
      vals.push(s);
    } else {
      const caseScores = (suite.results || []).map(packResultScore).filter(Number.isFinite);
      if (caseScores.length > 0 && suite.results.length === suite.total) {
        const avg = Math.round((caseScores.reduce((a, b) => a + b, 0) / caseScores.length) * 100) / 100;
        packScores[suite.id] = avg;
        vals.push(avg);
      }
    }
  }
  const overallScore = vals.length
    ? Math.round((vals.reduce((a, b) => a + b, 0) / vals.length) * 100) / 100
    : null;
  return {overallScore, packScores};
}

function classifyProxyFailureKind(requests, result) {
  if (result?.errorKind) return result.errorKind;
  if (result?.status === 'cancelled') return 'cancelled';
  const last = Array.isArray(requests) && requests.length ? requests[requests.length - 1] : null;
  if (last?.errorKind) return last.errorKind;
  if (last?.status === 504) return 'timeout';
  if (last?.status === 503 || last?.status === 429) return 'capacity_unavailable';
  if (last?.status >= 500 && last?.status < 600) return 'http_5xx';
  const summary = String(result?.summary || '');
  if (/timed out|timeout|aborted due to timeout/i.test(summary)) return 'timeout';
  if (/capacity_unavailable|503|429/i.test(summary)) return 'capacity_unavailable';
  if (/verifier|执行环境|sandbox/i.test(summary)) return 'verifier_crash';
  if (/ECONNRESET|EPIPE|socket hang up|fetch failed/i.test(summary)) return 'network_reset';
  return 'error';
}

export class BenchLocal extends EventEmitter {
  constructor(root, {
    runtime = process.env.SM75_BENCHLOCAL_RUNTIME || path.join(here, '../benchlocal-native'),
    forkProcess = fork,
    worker = path.join(here, 'benchlocal-native-worker.mjs'),
    verifiers,
    verifierKey,
    proxyLocal,
    proxyDocker,
    fetchImpl = fetch,
    onEvent = null,
  } = {}) {
    super();
    this.root = path.join(root, 'benchlocal');
    this.runtime = path.resolve(runtime);
    this.worker = worker;
    this.forkProcess = forkProcess;
    this.verifiers = verifiers || {};
    this.verifierKey = verifierKey ?? '';
    this.proxyLocal = proxyLocal || 'http://127.0.0.1:' + (process.env.SM75_CONSOLE_PORT || 1615) + '/benchlocal-inference/v1';
    this.proxyDocker = proxyDocker || process.env.SM75_BENCH_PROXY_BASE || 'http://sm75-bench-controller:1615/benchlocal-inference/v1';
    this.fetch = fetchImpl;
    this.onEvent = typeof onEvent === 'function' ? onEvent : null;
    this.proxy = new BenchLocalProxy({fetchImpl: fetchImpl === fetch ? null : fetchImpl});
    this.active = null;
    this.records = new Map();
    this.healthCache = null;
    this.execution = verifiers === undefined
      ? new OnDemandVerifiers({proxyHandler: (req, res) => this.proxy.handle(req, res)})
      : null;
    this.cleanupPromise = Promise.resolve();
    if (this.execution) {
      this.verifierKey = this.execution.key;
      this.verifiers = Object.fromEntries(EXECUTION_ROLES.map(id => [id, 'internal']));
      this.proxyDocker = 'http://127.0.0.1:1615/benchlocal-inference/v1';
    }
    // Lazy loading: NEVER eagerly read all historical meta.json files on construction!
    fs.mkdirSync(path.join(this.root, 'jobs'), {recursive: true, mode: 0o700});
    this.own(this.root);
    this.own(path.join(this.root, 'jobs'));
  }

  own(file) {
    if (process.getuid?.() === 0) {
      try { fs.chownSync(file, 1000, 1000); } catch {}
    }
  }

  file(id, name) {
    if (!UUID.test(id)) throw Error('评测记录不存在');
    return path.join(this.root, 'jobs', id, name);
  }

  atomicWriteJson(targetPath, obj) {
    const dir = path.dirname(targetPath);
    fs.mkdirSync(dir, {recursive: true, mode: 0o700});
    this.own(dir);
    const tmp = `${targetPath}.tmp.${crypto.randomUUID().slice(0, 8)}`;
    fs.writeFileSync(tmp, JSON.stringify(obj), {mode: 0o600});
    this.own(tmp);
    fs.renameSync(tmp, targetPath);
  }

  writeManifest(row) {
    const manifestPath = this.file(row.id, 'manifest.json');
    const manifest = {
      kind: row.kind,
      schemaVersion: row.schemaVersion,
      id: row.id,
      source: row.source,
      protocol: row.protocol,
      fixtureId: row.fixtureId,
      replayOf: row.replayOf,
      name: row.name,
      model: row.model,
      snapshot: row.snapshot,
      capabilities: row.capabilities,
      options: row.options,
      selection: row.selection,
      scenarioSelection: row.scenarioSelection,
      partialTest: row.partialTest,
      created: row.created,
      total: row.total,
      suites: (row.suites || []).map(({results, ...suiteMeta}) => {
        void results;
        return suiteMeta;
      }),
    };
    this.atomicWriteJson(manifestPath, manifest);
  }

  appendEvent(runId, event, active = null) {
    const line = JSON.stringify(event) + '\n';
    try {
      const journalPath = this.file(runId, 'events.jsonl');
      fs.appendFileSync(journalPath, line, {mode: 0o600});
      this.own(journalPath);
    } catch {}
    try { this.emit('event', event); } catch {}
    try { this.onEvent?.(event); } catch {}
    try { active?.onEvent?.(event); } catch {}
  }

  writeTrace(runId, suiteId, scenarioId, traceObj) {
    const safeSuite = sanitizeTraceSegment(suiteId, 'suiteId');
    const safeScenario = sanitizeTraceSegment(scenarioId, 'scenarioId');
    const relPath = `traces/${safeSuite}/${safeScenario}.json`;
    const absPath = this.file(runId, relPath);
    this.atomicWriteJson(absPath, traceObj);
    return relPath;
  }

  readTrace(runId, suiteId, scenarioId) {
    const safeSuite = sanitizeTraceSegment(suiteId, 'suiteId');
    const safeScenario = sanitizeTraceSegment(scenarioId, 'scenarioId');
    const absPath = this.file(runId, `traces/${safeSuite}/${safeScenario}.json`);
    if (!fs.existsSync(absPath)) return null;
    return JSON.parse(fs.readFileSync(absPath, 'utf8'));
  }

  /**
   * Lightweight summary-only `meta.json` persistence (<50 KB, zero `rawLog`/`requests`).
   * Called ONLY on suite completion, run end, cancel, rename, or import — NEVER on progress ticks.
   */
  persist(row) {
    const light = buildLightRow(row);
    this.atomicWriteJson(this.file(row.id, 'meta.json'), light);
  }

  reconstructFromJournal(id) {
    const manifestPath = this.file(id, 'manifest.json');
    if (!fs.existsSync(manifestPath)) return null;
    const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
    const row = {
      ...manifest,
      state: 'interrupted',
      done: 0,
      events: [],
      suites: (manifest.suites || []).map(s => ({...s, state: s.state || 'pending', score: s.score ?? null, results: []})),
    };
    const journalPath = this.file(id, 'events.jsonl');
    if (fs.existsSync(journalPath)) {
      const lines = fs.readFileSync(journalPath, 'utf8').split('\n');
      for (const line of lines) {
        if (!line.trim()) continue;
        let ev;
        try { ev = JSON.parse(line); } catch { continue; }
        if (ev.type === 'suite_started') {
          const suite = row.suites.find(s => s.id === ev.suiteId);
          if (suite) suite.state = 'running';
        } else if (ev.type === 'case_done') {
          const suite = row.suites.find(s => s.id === ev.suiteId);
          if (suite) {
            const entry = {
              scenarioId: ev.scenarioId,
              status: ev.status,
              score: ev.score,
              scoringScore: ev.scoringScore,
              durationMs: ev.durationMs,
              ttftMs: ev.ttftMs,
              attempts: ev.attempts,
              errorKind: ev.errorKind,
              summary: ev.summary,
              note: ev.note,
              tracePath: ev.tracePath,
              tokenUsage: {
                prompt_tokens: ev.promptTokens ?? null,
                completion_tokens: ev.completionTokens ?? null,
              },
            };
            const idx = suite.results.findIndex(r => r.scenarioId === ev.scenarioId);
            if (idx < 0) suite.results.push(entry);
            else suite.results[idx] = entry;
          }
          row.done = row.suites.reduce((n, s) => n + s.results.length, 0);
        } else if (ev.type === 'suite_done') {
          const suite = row.suites.find(s => s.id === ev.suiteId);
          if (suite) {
            suite.state = ev.state;
            suite.score = ev.score ?? null;
            if (ev.summary) suite.summary = ev.summary;
          }
        } else if (ev.type === 'run_done') {
          row.state = ev.state;
          row.completed = ev.completedAt || ev.time;
          if (ev.error) row.error = ev.error;
        }
      }
    }
    return restorePackScores(row);
  }

  loadRecordFromDisk(id) {
    if (!UUID.test(id)) return null;
    const jobDir = this.file(id, '');
    if (!fs.existsSync(jobDir)) return null;
    let row = null;
    const metaPath = this.file(id, 'meta.json');
    if (fs.existsSync(metaPath)) {
      try {
        row = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
        if (row.kind !== REPORT_KIND) row = this.legacy(row, {fromDisk: true});
        restorePackScores(row);
      } catch {
        row = null;
      }
    }
    if (!row) {
      try { row = this.reconstructFromJournal(id); } catch { row = null; }
    }
    if (!row) return null;
    const isLiveActive = this.active && this.active.id === id;
    if (!isLiveActive && !TERMINAL.has(row.state)) {
      row.state = 'interrupted';
      row.error ||= '服务重启，评测中断';
      row.completed ||= Date.now();
      try { this.persist(row); } catch {}
    }
    return buildLightRow(row);
  }

  catalog() {
    return JSON.parse(fs.readFileSync(path.join(this.runtime, 'catalog.json'), 'utf8'));
  }

  get busy() {
    return !!this.active;
  }

  list() {
    const jobsDir = path.join(this.root, 'jobs');
    let ids = [];
    try { ids = fs.readdirSync(jobsDir).filter(id => UUID.test(id)); } catch {}
    const rows = [];
    for (const id of ids) {
      const row = this.records.get(id) || this.loadRecordFromDisk(id);
      if (!row) continue;
      rows.push({
        ...row,
        events: undefined,
        suites: (row.suites || []).map(({results, scenarios, ...suite}) => {
          void scenarios;
          return {...suite, done: results?.length || 0};
        }),
      });
    }
    return rows.sort((a, b) => (b.created || 0) - (a.created || 0)).slice(0, 100);
  }

  detail(id) {
    let row = this.records.get(id);
    if (!row) {
      row = this.loadRecordFromDisk(id);
      if (row) this.records.set(id, row);
    }
    if (!row) throw Error('评测记录不存在');
    return row;
  }

  rename(id, name) {
    const row = this.detail(id);
    const next = {...row, name: normalizeRunName(name), nameUpdated: Date.now()};
    delete next.integrity;
    this.persist(next);
    row.name = next.name;
    row.nameUpdated = next.nameUpdated;
    delete row.integrity;
    return row;
  }

  async readiness(force = false) {
    if (this.execution) return this.execution.readiness(force);
    if (!force && this.healthCache && Date.now() - this.healthCache.at < 15_000) return this.healthCache.states;
    const states = {};
    await Promise.all(Object.entries(this.verifiers).map(async ([id, url]) => {
      if (!this.verifierKey) {
        states[id] = {ready: false, reason: '受管验证环境尚未配置'};
        return;
      }
      try {
        const response = await this.fetch(url + '/health', {signal: AbortSignal.timeout(2000)});
        const value = await response.json();
        states[id] = {ready: response.ok && value.ok, reason: response.ok ? '' : '验证环境尚未就绪'};
      } catch {
        states[id] = {ready: false, reason: '验证环境暂时不可用'};
      }
    }));
    this.healthCache = {at: Date.now(), states};
    return states;
  }

  legacy(old, {fromDisk = false} = {}) {
    const pack = this.catalog().packs.find(x => x.id === old.packId);
    if (!pack) throw Error('未知旧题包');
    let summary = old.summary;
    if (fromDisk) {
      try { summary ||= JSON.parse(fs.readFileSync(this.file(old.id, 'result.json'), 'utf8')); } catch {}
    }
    return {
      kind: REPORT_KIND,
      schemaVersion: 2,
      id: old.id,
      source: 'legacy',
      protocol: 'legacy-unknown',
      fixtureId: null,
      created: old.created || Date.now(),
      completed: old.completed,
      state: TERMINAL.has(old.state) ? old.state : 'interrupted',
      model: {id: old.model, name: old.model || old.profileName || '旧记录', profileName: old.profileName},
      snapshot: old.snapshot || {},
      options: {presetName: '旧版参数', generation: old.generation || {}, thinking: 'unknown'},
      selection: [pack.id],
      total: pack.scenarioCount,
      done: old.results?.length || 0,
      error: old.error,
      legacyTiming: true,
      suites: [{
        id: pack.id,
        name: pack.name,
        label: pack.label,
        version: old.packVersion || 'unknown',
        sourceDigest: 'unknown',
        scorerVersion: 'unknown',
        state: old.state,
        total: pack.scenarioCount,
        score: Object.values(old.scores || summary?.scores || {})[0]?.totalScore ?? null,
        results: (old.results || []).map(r => ({...r, durationMs: r.timings?.durationMs ?? null})),
      }],
    };
  }

  export(id, {detailed = false, format = 'json'} = {}) {
    const base = this.detail(id);
    let target = base;
    if (detailed) {
      target = structuredClone(base);
      for (const suite of target.suites || []) {
        suite.results = (suite.results || []).map(r => {
          if (r.rawLog !== undefined || r.requests !== undefined) return r;
          try {
            const trace = this.readTrace(id, suite.id, r.scenarioId);
            if (trace) return {...r, ...trace};
          } catch {}
          return r;
        });
      }
    }
    const report = portableReport(target, {detailed});
    return format === 'csv' ? reportCsv(report) : report;
  }

  import(value) {
    if (value?.packId && !value.kind) {
      value = this.legacy({...value, id: UUID.test(value.id || '') ? value.id : crypto.randomUUID()});
    }
    const report = restorePackScores(validateImportedReport(value, this.catalog()));
    const row = {...report, source: 'imported', sourceId: report.id, id: crypto.randomUUID(), importedAt: Date.now()};
    delete row.integrity;
    if (!TERMINAL.has(row.state)) row.state = 'interrupted';
    fs.mkdirSync(this.file(row.id, ''), {recursive: true, mode: 0o700});
    this.own(this.file(row.id, ''));
    for (const suite of row.suites || []) {
      for (const res of suite.results || []) {
        if (res.rawLog !== undefined || res.requests !== undefined || res.output !== undefined || res.trace !== undefined) {
          res.tracePath = this.writeTrace(row.id, suite.id, res.scenarioId, res);
        }
      }
    }
    const light = buildLightRow(row);
    this.records.set(light.id, light);
    this.persist(light);
    return light;
  }

  resetProgressWatchdog(active) {
    if (!active || active.cancelled) return;
    clearTimeout(active.idleTimer);
    active.lastProgressAt = Date.now();
    active.idleTimer = setTimeout(() => {
      void this.cancel(active.id, '评测超过 45 分钟无任何进展，已自动中止');
    }, ZERO_PROGRESS_MS);
    active.idleTimer.unref();
  }

  async resume(body, context) {
    const resumeSpec = body?.resume || body;
    return this.start({...body, resume: resumeSpec}, context);
  }

  async start(body, context) {
    await this.cleanupPromise;
    if (this.busy) throw Error('已有BenchLocal评测正在运行');
    if (body.packId !== undefined) throw Error('评测界面已更新，请刷新页面后重试');

    const catalog = this.catalog();
    const resumeSpec = body.resume && typeof body.resume === 'object' ? body.resume : null;
    let existingRow = null;
    let runId = crypto.randomUUID();
    let fixtureId = crypto.randomUUID();
    let skipCases = {};
    let priorResults = {};
    let replayOf;

    if (resumeSpec) {
      if (!UUID.test(resumeSpec.runId || '')) throw Error('续跑任务 ID 格式无效');
      runId = resumeSpec.runId;
      existingRow = this.records.get(runId) || this.loadRecordFromDisk(runId);
      if (resumeSpec.fixtureId && UUID.test(resumeSpec.fixtureId)) {
        fixtureId = resumeSpec.fixtureId;
      } else if (existingRow?.fixtureId && UUID.test(existingRow.fixtureId)) {
        fixtureId = existingRow.fixtureId;
      }
      if (resumeSpec.skipCases && typeof resumeSpec.skipCases === 'object') {
        for (const [pid, ids] of Object.entries(resumeSpec.skipCases)) {
          if (Array.isArray(ids)) skipCases[pid] = [...new Set(ids.map(String))];
        }
      }
      const existingByPack = new Map(
        (existingRow?.suites || []).map(suite => [
          suite.id,
          new Map((suite.results || []).filter(r => r && r.scenarioId).map(r => [r.scenarioId, stripHeavyCaseFields(r)])),
        ]),
      );
      const hydratePriorItem = (pid, item) => {
        if (!item || typeof item !== 'object' || !item.scenarioId) return null;
        const metaRow = existingByPack.get(pid)?.get(item.scenarioId) || null;
        let traceLight = null;
        try {
          const trace = this.readTrace(runId, pid, item.scenarioId);
          if (trace) traceLight = stripHeavyCaseFields(trace);
        } catch {}
        const merged = {
          ...(traceLight || {}),
          ...(metaRow || {}),
        };
        for (const [k, v] of Object.entries(stripHeavyCaseFields(item))) {
          if (v !== undefined) merged[k] = v;
        }
        return merged;
      };
      if (resumeSpec.priorResults && typeof resumeSpec.priorResults === 'object') {
        for (const [pid, arr] of Object.entries(resumeSpec.priorResults)) {
          if (Array.isArray(arr)) {
            priorResults[pid] = arr.map(item => hydratePriorItem(pid, item)).filter(Boolean);
          }
        }
      }
      for (const [pid, metaMap] of existingByPack.entries()) {
        const existingIds = new Set((priorResults[pid] || []).map(r => r.scenarioId));
        for (const [scId, metaItem] of metaMap.entries()) {
          if (!existingIds.has(scId)) {
            priorResults[pid] ||= [];
            priorResults[pid].push(hydratePriorItem(pid, metaItem));
            existingIds.add(scId);
          }
        }
      }
      for (const [pid, scIds] of Object.entries(skipCases)) {
        const existingIds = new Set((priorResults[pid] || []).map(r => r.scenarioId));
        for (const scId of scIds) {
          if (!existingIds.has(scId)) {
            const hydrated = hydratePriorItem(pid, {scenarioId: scId});
            if (hydrated && hydrated.status) {
              priorResults[pid] ||= [];
              priorResults[pid].push(hydrated);
              existingIds.add(scId);
            }
          }
        }
      }
    }

    const name = normalizeRunName(body.name ?? existingRow?.name ?? '');
    let selection = body.packIds ?? existingRow?.selection ?? catalog.packs.filter(x => x.defaultSelected).map(x => x.id);
    let optionsInput = body.options || {};

    if (!resumeSpec && body.replayId) {
      const previous = this.detail(body.replayId);
      if (previous.protocol !== PROTOCOL || !UUID.test(previous.fixtureId || '')) {
        throw Error('旧版或未知协议报告不能直接复用测试方案');
      }
      for (const suite of previous.suites) {
        if (!catalog.packs.some(x => x.id === suite.id && x.sourceDigest === suite.sourceDigest)) {
          throw Error('报告题库版本与本机不一致');
        }
      }
      selection = previous.selection;
      optionsInput = {
        ...previous.options.generation,
        samplingSource: previous.options.samplingSource ?? 'pack',
        modelCardRevision: previous.options.modelCardRevision,
        thinking: previous.options.thinking,
        effort: previous.options.effort,
        presetName: previous.options.presetName,
      };
      fixtureId = previous.fixtureId;
      replayOf = previous.id;
    } else if (resumeSpec && existingRow && (!body.options || !Object.keys(body.options).length)) {
      optionsInput = {
        ...(existingRow.options?.generation || {}),
        samplingSource: existingRow.options?.samplingSource ?? 'pack',
        modelCardRevision: existingRow.options?.modelCardRevision,
        thinking: existingRow.options?.thinking ?? 'default',
        effort: existingRow.options?.effort ?? 'default',
        presetName: existingRow.options?.presetName ?? '',
      };
    }

    if (
      !Array.isArray(selection)
      || !selection.length
      || selection.length > 9
      || new Set(selection).size !== selection.length
      || selection.some(id => !catalog.packs.some(p => p.id === id))
    ) {
      throw Error('请选择1–9个有效测试类目');
    }
    selection = catalog.packs.filter(p => selection.includes(p.id)).map(p => p.id);
    const options = normalizeOptions(optionsInput, context.capabilities);
    const contextLimit = Number(context.snapshot?.context);
    if (contextLimit > 0 && (options.generation.max_tokens >= contextLimit || options.generation.thinking_token_budget >= contextLimit)) {
      throw Error('生成上限和思考预算需小于当前模型上下文长度');
    }

    let scenarioSelection;
    if (body.scenarioSelection) {
      if (!body.scenarioSelection || typeof body.scenarioSelection !== 'object' || Array.isArray(body.scenarioSelection)) {
        throw Error('复测题目格式无效');
      }
      scenarioSelection = {};
      for (const [id, ids] of Object.entries(body.scenarioSelection)) {
        const pack = catalog.packs.find(p => p.id === id);
        if (!selection.includes(id) || !Array.isArray(ids) || !ids.length || new Set(ids).size !== ids.length || ids.some(s => !pack.scenarios.some(x => x.id === s))) {
          throw Error('复测题目不在题库中');
        }
        scenarioSelection[id] = ids;
      }
    }

    const tokenSecret = crypto.randomBytes(32).toString('hex');
    const active = {
      id: runId,
      context,
      cancelled: false,
      audit: new Map(),
      tokens: [tokenSecret],
      tokenSecret,
      child: null,
      onEvent: typeof context?.onEvent === 'function' ? context.onEvent : (typeof body?.onEvent === 'function' ? body.onEvent : null),
      lastProgressAt: Date.now(),
    };
    this.active = active;

    try {
      const needsExecution = selection.some(id => EXECUTION_ROLES.includes(id));
      if (this.execution && needsExecution) {
        await this.execution.activate(selection, active.id);
        this.verifiers = {...Object.fromEntries(EXECUTION_ROLES.map(id => [id, 'internal'])), ...this.execution.endpoints};
      }
      const needsReadinessCheck = selection.some(id => Boolean(this.verifiers[id]));
      if (needsReadinessCheck) {
        const readiness = await this.readiness(true);
        for (const id of selection) {
          if (this.verifiers[id] && !readiness[id]?.ready) {
            throw Error(catalog.packs.find(x => x.id === id).label + '：' + (readiness[id]?.reason || '验证环境不可用'));
          }
        }
      }
      if (active.cancelled) throw Error('评测已取消');

      const suites = selection.map(id => {
        const p = catalog.packs.find(x => x.id === id);
        const skipSet = new Set(skipCases[id] || []);
        const keptPrior = (priorResults[id] || [])
          .filter(r => r && skipSet.has(r.scenarioId))
          .map(stripHeavyCaseFields);
        const allSkipped = keptPrior.length === p.scenarioCount && keptPrior.every(r => r.status !== 'error' && r.status !== 'cancelled');
        const prevSuite = existingRow?.suites?.find(s => s.id === id);
        return {
          id,
          name: p.name,
          label: p.label,
          version: p.version,
          sourceDigest: p.sourceDigest,
          scorerVersion: p.scorerVersion,
          total: p.scenarioCount,
          scenarios: p.scenarios,
          state: allSkipped ? (prevSuite?.state || 'completed') : 'pending',
          score: allSkipped ? (prevSuite?.score ?? null) : null,
          summary: allSkipped ? prevSuite?.summary : undefined,
          results: keptPrior,
          defaults: p.samplingDefaults,
          defaultSource: '题包参数，未指定项沿用服务默认',
        };
      });

      const skippedCount = suites.reduce((n, s) => n + s.results.length, 0);
      const row = {
        kind: REPORT_KIND,
        schemaVersion: 2,
        id: active.id,
        source: 'native',
        protocol: PROTOCOL,
        fixtureId,
        replayOf,
        name,
        model: {id: context.model, name: context.modelName || context.model, profileName: context.profileName, identity: context.identity},
        snapshot: redactBenchLocal(context.snapshot || {}),
        capabilities: context.capabilities,
        options,
        selection,
        scenarioSelection,
        partialTest: !!scenarioSelection,
        created: existingRow?.created || Date.now(),
        resumedAt: resumeSpec ? Date.now() : undefined,
        state: 'running',
        done: skippedCount,
        events: [],
        total: selection.reduce((n, id) => n + (scenarioSelection?.[id]?.length || catalog.packs.find(p => p.id === id).scenarioCount), 0),
        suites,
      };
      active.row = row;

      const dir = this.file(row.id, '');
      fs.mkdirSync(dir, {recursive: true, mode: 0o700});
      this.own(dir);
      this.records.set(row.id, row);

      // Write manifest.json ONCE at start (or preserve existing manifest on resume).
      if (!resumeSpec || !fs.existsSync(this.file(row.id, 'manifest.json'))) {
        this.writeManifest(row);
      }
      this.persist(row);

      // Register deterministic HMAC token verifier on proxy (ZERO per-case IPC lease RPC!).
      const packsById = new Map(selection.map(id => [id, catalog.packs.find(p => p.id === id)]));
      this.proxy.registerRun({
        runId: row.id,
        secret: tokenSecret,
        packsById,
        options: row.options,
        context: active.context,
        onAudit: audit => {
          const key = `${audit.suiteId}/${audit.scenarioId}`;
          const list = active.audit.get(key) || [];
          if (list.length < this.proxy.maxRequestsPerScenario) list.push(audit);
          active.audit.set(key, list);
        },
        onHeartbeat: hb => {
          if (this.active !== active || active.cancelled) return;
          this.resetProgressWatchdog(active);
          this.appendEvent(row.id, {
            type: 'case_heartbeat',
            time: Date.now(),
            runId: row.id,
            suiteId: hb.suiteId,
            scenarioId: hb.scenarioId,
            liveTokens: hb.liveTokens ?? 0,
            elapsedMs: hb.elapsedMs ?? 0,
            ttftMs: hb.ttftMs ?? null,
          }, active);
        },
      });

      this.appendEvent(row.id, {
        type: 'run_started',
        time: Date.now(),
        runId: row.id,
        fixtureId,
        name: row.name,
        selection: row.selection,
        total: row.total,
        resumed: Boolean(resumeSpec),
        skippedCount,
      }, active);

      const input = {
        id: row.id,
        fixtureId,
        tokenSecret,
        selection,
        scenarioSelection,
        skipCases,
        priorResults,
        model: row.model,
        options,
        verifiers: Object.fromEntries(Object.entries(this.verifiers).filter(([id]) => selection.includes(id))),
        verifierMode: this.execution ? 'ondemand' : 'external',
        proxyLocal: this.proxyLocal,
        proxyDocker: this.proxyDocker,
      };
      const privateInput = this.file(row.id, 'input.json');
      const {tokenSecret: _omitted, ...publicInput} = input;
      void _omitted;
      fs.writeFileSync(privateInput, JSON.stringify(publicInput), {mode: 0o600});
      this.own(privateInput);

      active.tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'sm75-bench-worker-' + row.id + '-'));
      this.own(active.tempDir);
      const inputFile = path.join(active.tempDir, 'input.json');
      fs.writeFileSync(inputFile, JSON.stringify(input), {mode: 0o600});
      this.own(inputFile);

      const childOptions = {
        env: {
          PATH: process.env.PATH,
          HOME: active.tempDir,
          LANG: 'C.UTF-8',
          NVIDIA_VISIBLE_DEVICES: 'void',
          CUDA_VISIBLE_DEVICES: '',
          SM75_BENCH_VERIFIER_KEY: this.verifierKey,
          SM75_BENCHLOCAL_RUNTIME: this.runtime,
        },
        stdio: ['ignore', 'pipe', 'pipe', 'ipc'],
        execArgv: [],
      };
      if (process.getuid?.() === 0) {
        childOptions.uid = 1000;
        childOptions.gid = 1000;
      }

      active.child = this.forkProcess(this.worker, [inputFile], childOptions);
      // 24-hour hard cap + 45-minute zero-progress watchdog (replaces 6h wall-clock kill).
      active.hardTimer = setTimeout(() => void this.cancel(row.id, '测试达到 24 小时硬上限'), HARD_CAP_MS);
      active.hardTimer.unref();
      this.resetProgressWatchdog(active);

      let logSize = 0;
      const log = buffer => {
        if (logSize >= 65536) return;
        const text = redactScopedTokens(
          redactBenchLocal(String(buffer), [context.engineKey, this.verifierKey, ...active.tokens]),
        ).slice(0, 65536 - logSize);
        logSize += text.length;
        try { fs.appendFileSync(this.file(row.id, 'worker.log'), text, {mode: 0o600}); } catch {}
      };
      active.child.stdout?.on('data', log);
      active.child.stderr?.on('data', log);

      active.child.on('message', message => {
        if (message?.source !== 'sm75-benchlocal-native' || this.active !== active) return;
        try {
          this.message(active, message, catalog);
        } catch (error) {
          row.error = error.message;
          row.state = 'failed';
          this.persist(row);
          void this.cancel(row.id, error.message);
        }
      });

      active.child.once('error', error => {
        row.error = redactBenchLocal(error.message, [context.engineKey, this.verifierKey, ...active.tokens]);
        row.state = 'failed';
        this.persist(row);
      });

      active.child.once('close', () => {
        clearTimeout(active.hardTimer);
        clearTimeout(active.idleTimer);
        clearTimeout(active.force);
        this.proxy.revokeRun(row.id);
        active.audit.clear();
        if (!TERMINAL.has(row.state)) {
          row.state = active.cancelled ? 'cancelled' : 'failed';
          row.error ||= '评测进程提前结束';
        }
        row.completed ||= Date.now();
        for (const suite of row.suites) {
          if (['pending', 'running'].includes(suite.state)) {
            suite.state = active.cancelled ? 'cancelled' : 'interrupted';
          }
        }
        const {overallScore, packScores} = computeSuiteScoresMap(row);
        row.overallScore = overallScore;
        row.packScores = packScores;
        this.persist(row);
        if (!active.runDoneEmitted) {
          active.runDoneEmitted = true;
          this.appendEvent(row.id, {
            type: 'run_done',
            time: Date.now(),
            runId: row.id,
            state: row.state,
            done: row.done,
            total: row.total,
            overallScore,
            packScores,
            error: row.error ?? null,
            completedAt: row.completed,
          }, active);
        }
        if (this.active === active) this.active = null;
        this.cleanupWorker(active);
        if (this.execution) this.cleanupPromise = this.execution.release();
      });

      return row;
    } catch (error) {
      this.proxy.revokeRun(active.id);
      if (active.row) {
        active.row.state = 'failed';
        active.row.error = error.message;
        this.persist(active.row);
      }
      if (this.active === active) this.active = null;
      this.cleanupWorker(active);
      if (this.execution) await this.execution.release();
      throw error;
    }
  }

  cleanupWorker(active) {
    if (!active.tempDir) return;
    const target = path.resolve(active.tempDir);
    const parent = path.resolve(os.tmpdir());
    if (path.dirname(target) !== parent || !path.basename(target).startsWith('sm75-bench-worker-' + active.id + '-')) {
      throw Error('评测临时目录校验失败');
    }
    fs.rmSync(target, {recursive: true, force: true});
    active.tempDir = null;
  }

  message(active, m, catalog) {
    const row = active.row;
    const suite = row.suites.find(x => x.id === m.packId);
    const pack = catalog.packs.find(x => x.id === m.packId);

    // Backward-compatible legacy IPC lease support if worker didn't use deterministic tokenSecret.
    if (m.kind === 'lease') {
      if (!suite || !pack.scenarios.some(x => x.id === m.scenarioId) || active.cancelled) {
        throw Error('无效的题目授权');
      }
      const token = this.proxy.allocate({
        runId: row.id,
        pack,
        scenarioId: m.scenarioId,
        options: row.options,
        context: active.context,
        onAudit: audit => {
          const key = `${pack.id}/${m.scenarioId}`;
          const list = active.audit.get(key) || [];
          if (list.length < this.proxy.maxRequestsPerScenario) list.push(audit);
          active.audit.set(key, list);
        },
      });
      active.tokens.push(token);
      active.child.send({source: 'sm75-benchlocal-parent', kind: 'lease', rpcId: m.rpcId, token});
      return;
    }

    m = redactBenchLocal(m, [active.context.engineKey, this.verifierKey, ...active.tokens]);

    if (m.kind === 'suite-started' && suite) {
      this.resetProgressWatchdog(active);
      suite.state = 'running';
      this.appendEvent(row.id, {
        type: 'suite_started',
        time: Date.now(),
        runId: row.id,
        suiteId: suite.id,
        name: suite.name,
        label: suite.label,
        total: suite.total,
        skippedCount: m.skippedCount ?? suite.results.length,
      }, active);
    } else if (m.kind === 'scenario-started' && suite) {
      this.resetProgressWatchdog(active);
      row.current = {suiteId: suite.id, scenarioId: m.scenarioId};
      suite.current = m.scenarioId;
      const idx = suite.scenarios.findIndex(s => s.id === m.scenarioId);
      this.appendEvent(row.id, {
        type: 'case_started',
        time: Date.now(),
        runId: row.id,
        suiteId: suite.id,
        scenarioId: m.scenarioId,
        index: idx >= 0 ? idx + 1 : suite.results.length + 1,
        total: suite.total,
      }, active);
    } else if (m.kind === 'progress') {
      // Progress ticks stay lightweight in memory (zero disk rewrite!).
      this.resetProgressWatchdog(active);
      row.events.push({time: Date.now(), suiteId: m.packId, scenarioId: m.scenarioId, message: m.event?.message || ''});
      if (row.events.length > 60) row.events = row.events.slice(-60);
    } else if (m.kind === 'scenario-result' && suite) {
      this.resetProgressWatchdog(active);
      if (!pack.scenarios.some(x => x.id === m.result.scenarioId)) throw Error('题目结果不匹配');
      const auditKey = `${suite.id}/${m.result.scenarioId}`;
      const requests = active.audit.get(auditKey) || [];
      // Immediately evict request list from proxy/runner RAM!
      active.audit.delete(auditKey);

      const usages = requests.map(x => x.usage).filter(Boolean);
      const sum = k => (usages.length && usages.every(u => Number.isFinite(u[k]))
        ? usages.reduce((n, u) => n + u[k], 0)
        : null);
      const ttftVals = requests.map(x => x.ttftMs).filter(Number.isFinite);
      const ttftMs = ttftVals.length ? ttftVals[0] : null;
      const attempts = requests.reduce((n, x) => n + (Number.isFinite(x.attempts) ? x.attempts : 1), 0) || 1;
      const promptTokens = sum('prompt_tokens');
      const completionTokens = sum('completion_tokens');
      const totalTokens = sum('total_tokens');

      let fullResult = {
        ...m.result,
        requests,
        ttftMs,
        attempts,
        tokenUsage: {
          requests: requests.length,
          available: usages.length,
          prompt_tokens: promptTokens,
          completion_tokens: completionTokens,
          total_tokens: totalTokens,
        },
      };
      const requestFailed = x => x.status >= 400 || !!x.response?.error;
      const terminalFailure = !requests.length
        || requests.every(requestFailed)
        || (requestFailed(requests.at(-1)) && /request timed out|provider returned error|aborted due to timeout/i.test(fullResult.summary || ''));
      if (terminalFailure && !active.cancelled && fullResult.status !== 'error') {
        fullResult = {
          ...fullResult,
          upstreamSummary: fullResult.summary,
          scoringStatus: fullResult.status,
          scoringScore: fullResult.score,
          status: 'error',
          errorKind: classifyProxyFailureKind(requests, fullResult),
          summary: requests.length ? '模型请求失败，请查看本题执行轨迹' : '未收到本题模型请求，请检查执行环境与客户端参数',
        };
      } else if (fullResult.status === 'error' && !fullResult.errorKind) {
        fullResult.errorKind = classifyProxyFailureKind(requests, fullResult);
      }

      // Persist heavy trace ONCE to `traces/<packId>/<scenarioId>.json` (retaining scoring metadata
      // such as `points` and `hierarchyViolation` for faithful resume hydration), then evict heavy fields from RAM!
      const tracePath = this.writeTrace(row.id, suite.id, fullResult.scenarioId, {
        ...stripHeavyCaseFields(fullResult),
        scenarioId: fullResult.scenarioId,
        suiteId: suite.id,
        status: fullResult.status,
        score: fullResult.score ?? null,
        scoringScore: fullResult.scoringScore ?? null,
        durationMs: fullResult.durationMs ?? null,
        ttftMs,
        promptTokens,
        completionTokens,
        attempts,
        errorKind: fullResult.errorKind ?? null,
        summary: fullResult.summary ?? null,
        upstreamSummary: fullResult.upstreamSummary ?? null,
        note: fullResult.note ?? null,
        rawLog: fullResult.rawLog ?? null,
        requests: fullResult.requests ?? [],
        output: fullResult.output ?? null,
        trace: fullResult.trace ?? null,
        evaluation: fullResult.evaluation ?? fullResult.verifier ?? null,
        error: fullResult.error ?? null,
        tokenUsage: fullResult.tokenUsage,
        completedAt: Date.now(),
      });

      const lightResult = {
        ...stripHeavyCaseFields(fullResult),
        tracePath,
      };
      const index = suite.results.findIndex(x => x.scenarioId === lightResult.scenarioId);
      if (index < 0) suite.results.push(lightResult);
      else suite.results[index] = lightResult;
      delete suite.current;
      row.done = row.suites.reduce((n, s) => n + s.results.length, 0);

      // Append O(1) case_done event to events.jsonl (zero full-report rewrite!).
      this.appendEvent(row.id, {
        type: 'case_done',
        time: Date.now(),
        runId: row.id,
        suiteId: suite.id,
        scenarioId: lightResult.scenarioId,
        status: lightResult.status,
        score: lightResult.score ?? null,
        scoringScore: lightResult.scoringScore ?? null,
        durationMs: lightResult.durationMs ?? null,
        ttftMs,
        promptTokens,
        completionTokens,
        attempts,
        errorKind: lightResult.errorKind ?? null,
        summary: lightResult.summary ?? '',
        note: lightResult.note ?? '',
        tracePath,
        done: row.done,
        total: row.total,
      }, active);
    } else if (m.kind === 'suite-result' && suite) {
      this.resetProgressWatchdog(active);
      const errors = suite.results.some(x => ['error', 'cancelled'].includes(x.status)) || Boolean(m.error);
      suite.summary = m.summary;
      if (m.error) suite.error = m.error;
      if (m.errorKind) suite.errorKind = m.errorKind;
      suite.score = m.complete && Number.isFinite(m.summary?.totalScore) ? m.summary.totalScore : null;
      suite.state = errors ? 'failed' : (m.complete ? 'completed' : 'partial');
      suite.protocolFingerprint = digest({protocol: PROTOCOL, source: suite.sourceDigest, options: row.options});

      const passed = suite.results.filter(r => r.status === 'pass').length;
      const failed = suite.results.filter(r => r.status === 'fail' || r.status === 'partial').length;
      const errored = suite.results.filter(r => r.status === 'error').length;
      const cancelled = suite.results.filter(r => r.status === 'cancelled').length;

      this.appendEvent(row.id, {
        type: 'suite_done',
        time: Date.now(),
        runId: row.id,
        suiteId: suite.id,
        state: suite.state,
        score: suite.score,
        complete: Boolean(m.complete),
        done: suite.results.length,
        total: suite.total,
        passed,
        failed,
        errored,
        cancelled,
        error: suite.error ?? null,
        summary: suite.summary ?? null,
        protocolFingerprint: suite.protocolFingerprint,
      }, active);
      // Lightweight summary meta.json written once per suite completion (<50 KB).
      this.persist(row);
    } else if (m.kind === 'finished') {
      row.state = active.cancelled || m.cancelled
        ? 'cancelled'
        : (row.suites.some(x => x.state === 'failed') ? 'failed' : 'completed');
      row.completed = Date.now();
      delete row.current;
      const {overallScore, packScores} = computeSuiteScoresMap(row);
      row.overallScore = overallScore;
      row.packScores = packScores;
      this.persist(row);
      active.runDoneEmitted = true;
      this.appendEvent(row.id, {
        type: 'run_done',
        time: Date.now(),
        runId: row.id,
        state: row.state,
        done: row.done,
        total: row.total,
        overallScore,
        packScores,
        error: row.error ?? null,
        completedAt: row.completed,
      }, active);
    } else if (m.kind === 'error') {
      row.state = active.cancelled ? 'cancelled' : 'failed';
      row.error = m.message;
      row.completed = Date.now();
      this.persist(row);
    }
  }

  async cancel(id, reason = '测试已取消') {
    if (!this.active || this.active.id !== id) return this.detail(id);
    const active = this.active;
    active.cancelled = true;
    clearTimeout(active.hardTimer);
    clearTimeout(active.idleTimer);
    this.proxy.revokeRun(id);
    if (active.row) {
      active.row.state = 'cancelling';
      active.row.error = reason;
      this.persist(active.row);
    }
    active.child?.kill('SIGTERM');
    const selection = active.row?.selection || [];
    if (this.execution) {
      await this.execution.release();
    } else {
      await Promise.all(
        selection
          .filter(sid => this.verifiers[sid])
          .map(async sid => {
            try {
              await this.fetch(this.verifiers[sid] + '/cancel', {
                method: 'POST',
                headers: {Authorization: 'Bearer ' + this.verifierKey, 'Content-Type': 'application/json'},
                body: JSON.stringify({hardStop: true}),
                signal: AbortSignal.timeout(3000),
              });
            } catch {}
          }),
      );
    }
    if (active.child) {
      active.force = setTimeout(() => {
        try { active.child.kill('SIGKILL'); } catch {}
      }, 10_000);
      active.force.unref();
    }
    return active.row || {id, state: 'cancelled'};
  }

  async close() {
    if (this.active) await this.cancel(this.active.id, '服务停止，测试已取消');
    await this.cleanupPromise;
    if (this.execution) await this.execution.close();
  }
}
