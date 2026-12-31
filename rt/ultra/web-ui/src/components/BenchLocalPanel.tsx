import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronUp,
  Download,
  Edit2,
  Play,
  RefreshCw,
  RotateCcw,
  Save,
  SlidersHorizontal,
  Square,
  Trash2,
  Upload,
  Wrench,
  X,
} from 'lucide-react';
import { ApiError, api } from '../api/client';
import type {
  BenchLocalDetailCard,
  BenchLocalEffort,
  BenchLocalExportFormat,
  BenchLocalJobDetail,
  BenchLocalJobSummary,
  BenchLocalPack,
  BenchLocalPackScenario,
  BenchLocalPreset,
  BenchLocalSampling,
  BenchLocalScenarioResult,
  BenchLocalState,
  BenchLocalThinkingCapabilities,
} from '../api/types';
import { useApp } from '../state/AppContext';
import '../styles/chat-bench-b8.css';
import {
  THINKING_TIER_LABELS,
  formatThinkingTierLabel,
  getMaxSupportedEffort,
  getSupportedBenchEfforts,
} from '../utils/thinking';
import { ConfirmDialog } from './ConfirmDialog';

type BenchLocalEffortValue = BenchLocalEffort | 'custom';

const COMPARE_COLORS = ['#3b82f6', '#f59e0b', '#10b981'];
const COMPARE_DASH = [undefined, '6 3', '2 3'];
const DEFAULT_REQUEST_TIMEOUT = 300;
const HIGH_EFFORT_REQUEST_TIMEOUT = 600;
const XHIGH_EFFORT_REQUEST_TIMEOUT = 900;
const MAX_REQUEST_TIMEOUT = 3600;
const FALLBACK_RECONCILE_POLL_MS = 15_000;
const CASE_TRACE_CACHE_MAX = 16;
const FALLBACK_DEFAULT_PACKS = [
  'toolcall-15',
  'dataextract-15',
  'instructfollow-15',
  'reasonmath-15',
  'bugfind-15',
  'hermesagent-20',
];
const BUDGET_PRESETS: Record<string, number> = {
  low: 1024,
  medium: 4096,
  high: 16384,
};
const PREFS_KEY = 'sm75-benchlocal-beta5-prefs';
const PREFS_LEGACY_KEY = 'sm75-benchlocal-beta3-prefs';
const VIEW_KEY = 'sm75-benchlocal-beta5-view';
const VIEW_LEGACY_KEY = 'sm75-benchlocal-beta3-view';

const STATE_LABELS: Record<string, string> = {
  pending: '待测试',
  queued: '排队中',
  running: '正在测试',
  cancelling: '正在停止',
  completed: '已完成',
  complete: '已完成',
  cancelled: '已取消',
  failed: '存在执行错误',
  interrupted: '已中断',
  partial: '部分复测',
};

const RESULT_LABELS: Record<string, string> = {
  pass: '通过',
  passed: '通过',
  ok: '通过',
  partial: '部分得分',
  warn: '部分得分',
  fail: '未通过',
  failed: '未通过',
  error: '执行异常',
  cancelled: '已取消',
  running: '正在测试',
  missing: '未测',
  pending: '未测',
};

const SAMPLING_KEYS = [
  'temperature',
  'max_tokens',
  'thinking_token_budget',
  'request_timeout_seconds',
  'top_p',
  'top_k',
  'min_p',
  'repetition_penalty',
  'presence_penalty',
  'frequency_penalty',
  'seed',
] as const;

type SamplingKey = (typeof SAMPLING_KEYS)[number];
type SamplingForm = Record<SamplingKey, string>;

const EMPTY_SAMPLING_FORM: SamplingForm = {
  temperature: '',
  max_tokens: '',
  thinking_token_budget: '',
  request_timeout_seconds: '',
  top_p: '',
  top_k: '',
  min_p: '',
  repetition_penalty: '',
  presence_penalty: '',
  frequency_penalty: '',
  seed: '',
};

const SAMPLING_META: Array<{
  key: SamplingKey;
  label: string;
  step?: string;
  min?: string;
  max?: string;
  placeholder?: string;
}> = [
  { key: 'temperature', label: '温度', step: '0.05', min: '0' },
  { key: 'max_tokens', label: '最大生成 Token', step: '1', min: '1' },
  { key: 'thinking_token_budget', label: '思考预算 Token', step: '1', min: '1' },
  {
    key: 'request_timeout_seconds',
    label: '单题超时 (秒)',
    step: '1',
    min: '1',
    max: String(MAX_REQUEST_TIMEOUT),
    placeholder: '300',
  },
  { key: 'top_p', label: '核采样 (Top-P)', step: '0.01', min: '0' },
  { key: 'top_k', label: '候选词数 (Top-K)', step: '1', min: '-1' },
  { key: 'min_p', label: '最小概率 (Min-P)', step: '0.01', min: '0' },
  { key: 'repetition_penalty', label: '重复惩罚', step: '0.05', min: '0' },
  { key: 'presence_penalty', label: '存在惩罚', step: '0.1' },
  { key: 'frequency_penalty', label: '频率惩罚', step: '0.1' },
  { key: 'seed', label: '随机种子', step: '1', placeholder: '随机' },
];

function asRec(v: unknown): Record<string, unknown> | null {
  return v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
}

function asNum(v: unknown): number | null {
  if (typeof v === 'number' && Number.isFinite(v)) return v;
  return null;
}

function asStr(v: unknown): string | null {
  return typeof v === 'string' && v.trim() ? v : null;
}

function safeFormat(value: unknown): string {
  if (value === null || value === undefined) return '';
  if (typeof value === 'string') return value;
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}

function canonical(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonical);
  if (value && typeof value === 'object') {
    const rec = value as Record<string, unknown>;
    return Object.fromEntries(
      Object.keys(rec)
        .sort()
        .map((k) => [k, canonical(rec[k])]),
    );
  }
  return value;
}

function isTerminal(state?: string): boolean {
  const s = (state || '').toLowerCase();
  return (
    s === 'completed' ||
    s === 'complete' ||
    s === 'failed' ||
    s === 'cancelled' ||
    s === 'interrupted'
  );
}

function isDoneState(state?: string): boolean {
  const s = (state || '').toLowerCase();
  return s === 'completed' || s === 'complete';
}

function fmtScore(v: number | null | undefined): string {
  return typeof v === 'number' && Number.isFinite(v) ? v.toFixed(1) : '—';
}

function fmtDuration(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) return '—';
  if (ms < 1000) return `${Math.round(ms)}ms`;
  if (ms < 60_000) return `${(ms / 1000).toFixed(1)}s`;
  return `${(ms / 60_000).toFixed(1)}m`;
}

function fmtTs(raw?: number): string {
  if (!raw || !Number.isFinite(raw)) return '';
  const ms = raw < 1e12 ? raw * 1000 : raw;
  return new Date(ms).toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  });
}

function packLabelOf(p: BenchLocalPack): string {
  return p.label || p.name || p.id;
}

function packCountOf(p: BenchLocalPack): number {
  if (typeof p.scenarioCount === 'number' && Number.isFinite(p.scenarioCount)) return p.scenarioCount;
  if (typeof p.count === 'number' && Number.isFinite(p.count)) return p.count;
  return Array.isArray(p.scenarios) ? p.scenarios.length : 0;
}

function defaultPackIds(packs: BenchLocalPack[]): string[] {
  const marked = packs.filter((p) => p.defaultSelected !== false && p.defaultSelected === true);
  if (marked.length > 0) return marked.map((p) => p.id);
  const fallback = packs.filter((p) => FALLBACK_DEFAULT_PACKS.includes(p.id)).map((p) => p.id);
  if (fallback.length > 0) return fallback;
  return packs.filter((p) => p.defaultSelected !== false).slice(0, 6).map((p) => p.id);
}

interface ExtendedScenarioResult extends BenchLocalScenarioResult {
  summary?: string;
  rawLog?: string;
  requests?: unknown[];
  toolCalls?: unknown;
  tokenUsage?: unknown;
  errorKind?: string;
  requestTimeoutSeconds?: number | null;
  scoringScore?: number | null;
  attempts?: number | null;
}

export interface BenchLocalLiveEvent {
  event:
    | 'run_started'
    | 'suite_started'
    | 'case_started'
    | 'case_heartbeat'
    | 'case_done'
    | 'suite_done'
    | 'run_done'
    | string;
  runId: string;
  state?: string;
  packId?: string;
  scenarioId?: string;
  status?: string;
  score?: number | null;
  scoringScore?: number | null;
  durationMs?: number | null;
  ttftMs?: number | null;
  promptTokens?: number | null;
  completionTokens?: number | null;
  attempts?: number | null;
  errorKind?: string | null;
  summary?: string | null;
  note?: string | null;
  done?: number;
  total?: number;
  liveTokens?: number | null;
  elapsedMs?: number | null;
  overallScore?: number | null;
  error?: string | null;
  updatedAt?: number;
}

interface LiveCaseProgress {
  runId: string;
  packId: string | null;
  scenarioId: string | null;
  liveTokens: number | null;
  baseElapsedMs: number | null;
  anchorLocalMs: number;
  ttftMs: number | null;
  attempts: number | null;
}

interface ResumePlanInfo {
  runId: string;
  completed: number;
  total: number;
  remaining: number;
  errorOrCancelled: number;
}

interface OptionalBenchClientMethods {
  getBenchCase?: (id: string, packId: string, scenarioId: string) => Promise<unknown>;
  getBenchLocalCase?: (id: string, packId: string, scenarioId: string) => Promise<unknown>;
  resumeBenchLocal?: (id: string) => Promise<unknown>;
}

function isUnauthorizedError(err: unknown): boolean {
  if (err instanceof ApiError && err.status === 401) return true;
  const rec = asRec(err);
  if (rec && asNum(rec.status) === 401) return true;
  if (err instanceof Error && /\bHTTP\s*401\b|401\s*Unauthorized/i.test(err.message)) {
    return true;
  }
  return false;
}

function resolveAutoRequestTimeoutSeconds(
  thinkingMode: 'default' | 'off' | 'on',
  thinkingEffort: BenchLocalEffortValue,
  customBudgetRaw?: string,
): number {
  if (thinkingMode !== 'on') return DEFAULT_REQUEST_TIMEOUT;
  if (thinkingEffort === 'xhigh') return XHIGH_EFFORT_REQUEST_TIMEOUT;
  if (thinkingEffort === 'high') return HIGH_EFFORT_REQUEST_TIMEOUT;
  if (thinkingEffort === 'custom') {
    const budget = Number((customBudgetRaw || '').trim());
    if (Number.isFinite(budget) && budget > 0) {
      if (budget > 16384) return XHIGH_EFFORT_REQUEST_TIMEOUT;
      if (budget >= 8192) return HIGH_EFFORT_REQUEST_TIMEOUT;
      return DEFAULT_REQUEST_TIMEOUT;
    }
    return HIGH_EFFORT_REQUEST_TIMEOUT;
  }
  return DEFAULT_REQUEST_TIMEOUT;
}

async function parseBenchFetchJson(resp: Response): Promise<unknown> {
  const text = await resp.text();
  let parsed: unknown = null;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = null;
    }
  }
  if (!resp.ok) {
    const obj = asRec(parsed);
    const errField = obj?.error;
    const msg =
      typeof errField === 'string'
        ? errField
        : asStr(asRec(errField)?.message) || asStr(obj?.message) || text || `HTTP ${resp.status}`;
    const code = asStr(asRec(errField)?.code) || asStr(obj?.code) || undefined;
    throw new ApiError(resp.status, msg, code);
  }
  return parsed;
}

async function fetchBenchCaseDetail(
  id: string,
  packId: string,
  scenarioId: string,
): Promise<unknown> {
  const extApi = api as unknown as OptionalBenchClientMethods;
  if (typeof extApi.getBenchCase === 'function') {
    return extApi.getBenchCase(id, packId, scenarioId);
  }
  if (typeof extApi.getBenchLocalCase === 'function') {
    return extApi.getBenchLocalCase(id, packId, scenarioId);
  }
  const qs = new URLSearchParams({ id, packId, scenarioId });
  const resp = await fetch(`/console-api/benchlocal/case?${qs.toString()}`, {
    credentials: 'same-origin',
  });
  return parseBenchFetchJson(resp);
}

async function postResumeBenchLocal(
  id: string,
): Promise<{ id: string; state?: string }> {
  const extApi = api as unknown as OptionalBenchClientMethods;
  let raw: unknown;
  if (typeof extApi.resumeBenchLocal === 'function') {
    raw = await extApi.resumeBenchLocal(id);
  } else {
    const resp = await fetch('/console-api/benchlocal/resume', {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id }),
    });
    raw = await parseBenchFetchJson(resp);
  }
  const rec = asRec(raw);
  return {
    id: asStr(rec?.id) || id,
    state: asStr(rec?.state) || undefined,
  };
}

function hasInlineCaseTrace(r: ExtendedScenarioResult | null | undefined): boolean {
  if (!r) return false;
  if (typeof r.rawLog === 'string' && r.rawLog.length > 0) return true;
  if (Array.isArray(r.requests) && r.requests.length > 0) return true;
  if (r.output !== undefined && r.output !== null) return true;
  return false;
}

function normalizeCaseTracePayload(raw: unknown): Partial<ExtendedScenarioResult> {
  const top = asRec(raw);
  if (!top) return {};
  const nested = asRec(top.case) || asRec(top.result) || asRec(top.scenario);
  const ro = nested ? { ...top, ...nested } : top;
  const usage = asRec(ro.tokenUsage) || asRec(ro.token_usage);
  const out: Partial<ExtendedScenarioResult> = {};

  const sid = asStr(ro.scenarioId) || asStr(ro.id);
  if (sid) out.scenarioId = sid;
  const pid = asStr(ro.packId);
  if (pid) out.packId = pid;
  const title = asStr(ro.title) || asStr(ro.name);
  if (title) out.title = title;
  const status = asStr(ro.status);
  if (status) out.status = status;

  const sc = asNum(ro.score) ?? asNum(ro.scoringScore);
  if (sc !== null) out.score = sc;
  const maxSc = asNum(ro.maxScore);
  if (maxSc !== null) out.maxScore = maxSc;
  const pts = asNum(ro.points);
  if (pts !== null) out.points = pts;
  const maxPts = asNum(ro.maxPoints);
  if (maxPts !== null) out.maxPoints = maxPts;
  const ttft = asNum(ro.ttftMs);
  if (ttft !== null) out.ttftMs = ttft;
  const elapsed = asNum(ro.elapsedMs);
  if (elapsed !== null) out.elapsedMs = elapsed;
  const dur = asNum(ro.durationMs) ?? elapsed;
  if (dur !== null) out.durationMs = dur;

  const pTok = asNum(ro.promptTokens) ?? asNum(usage?.prompt_tokens) ?? asNum(usage?.promptTokens);
  if (pTok !== null) out.promptTokens = pTok;
  const cTok =
    asNum(ro.completionTokens) ?? asNum(usage?.completion_tokens) ?? asNum(usage?.completionTokens);
  if (cTok !== null) out.completionTokens = cTok;

  if (typeof ro.prompt === 'string' && ro.prompt.length > 0) out.prompt = ro.prompt;
  if (typeof ro.response === 'string' && ro.response.length > 0) out.response = ro.response;
  const reasoning = asStr(ro.reasoning) || asStr(ro.reasoningContent) || asStr(ro.reasoning_content);
  if (reasoning) out.reasoning = reasoning;
  if (ro.output !== undefined) out.output = ro.output;
  if (ro.trace !== undefined) out.trace = ro.trace;
  if (ro.evaluation !== undefined) out.evaluation = ro.evaluation;

  const upSum = asStr(ro.upstreamSummary);
  if (upSum) out.upstreamSummary = upSum;
  const note = asStr(ro.note);
  if (note) out.note = note;
  if (Array.isArray(ro.checks)) out.checks = ro.checks as BenchLocalScenarioResult['checks'];
  if (ro.error !== undefined) out.error = asStr(ro.error);
  const summary = asStr(ro.summary);
  if (summary) out.summary = summary;

  const rawLog =
    typeof ro.rawLog === 'string'
      ? ro.rawLog
      : typeof ro.raw_log === 'string'
        ? ro.raw_log
        : undefined;
  if (rawLog !== undefined) out.rawLog = rawLog;
  if (Array.isArray(ro.requests)) out.requests = ro.requests;
  if (ro.toolCalls !== undefined) out.toolCalls = ro.toolCalls;
  else if (ro.tool_calls !== undefined) out.toolCalls = ro.tool_calls;
  if (ro.tokenUsage !== undefined || ro.token_usage !== undefined) {
    out.tokenUsage = ro.tokenUsage ?? ro.token_usage;
  }
  const errKind = asStr(ro.errorKind);
  if (errKind) out.errorKind = errKind;
  const reqTimeout = asNum(ro.requestTimeoutSeconds);
  if (reqTimeout !== null) out.requestTimeoutSeconds = reqTimeout;
  const attempts = asNum(ro.attempts);
  if (attempts !== null) out.attempts = attempts;

  return out;
}

interface NormalizedSuite {
  id: string;
  name: string;
  label: string;
  sourceDigest?: string;
  score: number | null;
  done: number;
  total: number;
  current?: string | null;
  defaults?: unknown;
  scenarios: BenchLocalPackScenario[];
  results: ExtendedScenarioResult[];
}

function packResultScore(r: ExtendedScenarioResult | undefined | null): number | null {
  if (!r) return null;
  if ((r.status || '').toLowerCase() === 'cancelled') return null;
  const ro = r as unknown as Record<string, unknown>;
  if (typeof r.score === 'number' && Number.isFinite(r.score)) return r.score;
  const sc = asNum(ro.scoringScore);
  if (sc !== null) return sc;
  const st = String(ro.scoringStatus || '').toLowerCase();
  if ((st === 'pass' || st === 'partial' || st === 'fail') && typeof r.rawLog === 'string') {
    const matches = Array.from(
      r.rawLog.matchAll(/(?:^|\n)verdict=(pass|partial|fail)\nscore=(\d+(?:\.\d+)?)\nsummary=/g),
    );
    const last = matches[matches.length - 1];
    const parsed = last ? Number(last[2]) : NaN;
    if (last && last[1] === st && Number.isFinite(parsed) && parsed >= 0 && parsed <= 100) return parsed;
  }
  return null;
}

function normalizeStatusKey(status?: string): 'pass' | 'partial' | 'fail' | 'error' | 'running' | 'missing' {
  const s = (status || '').toLowerCase();
  if (s === 'pass' || s === 'passed' || s === 'ok') return 'pass';
  if (s === 'partial' || s === 'warn') return 'partial';
  if (s === 'fail' || s === 'failed') return 'fail';
  if (s === 'error' || s === 'timeout') return 'error';
  if (s === 'running') return 'running';
  return 'missing';
}

function outcomeLabel(result: ExtendedScenarioResult | undefined | null, fallbackState?: string): string {
  const st = (result?.status || fallbackState || 'missing').toLowerCase();
  if (st === 'error') {
    const reqErrors = (result?.requests || []).map((r) => safeFormat(asRec(asRec(r)?.response)?.error));
    const cause = [result?.upstreamSummary, result?.summary, result?.error, ...reqErrors].join(' ');
    if (result?.errorKind === 'timeout' || /timed?\s*out|timeout|请求超时/i.test(cause)) return '请求超时';
    if (
      (result?.requests || []).some((r) => {
        const ro = asRec(r);
        return (asNum(ro?.status) ?? 0) >= 400 || Boolean(asRec(ro?.response)?.error);
      })
    ) {
      return '模型请求异常';
    }
  }
  return RESULT_LABELS[st] || '未测';
}

function extractSuites(detail: BenchLocalJobSummary | BenchLocalJobDetail | null | undefined): NormalizedSuite[] {
  if (!detail) return [];
  const rawSuites = Array.isArray(detail.suites) ? detail.suites : [];
  if (rawSuites.length > 0) {
    return rawSuites.map((s) => {
      const so = s as unknown as Record<string, unknown>;
      const sid = asStr(so.id) || asStr(so.name) || 'suite';
      const rawResults = Array.isArray(so.results) ? so.results : [];
      const results: ExtendedScenarioResult[] = rawResults.map((r, idx) => {
        const ro = asRec(r) || {};
        const usage = asRec(ro.tokenUsage) || asRec(ro.token_usage);
        return {
          scenarioId: asStr(ro.scenarioId) || asStr(ro.id) || `${sid}-${idx + 1}`,
          packId: asStr(ro.packId) || sid,
          title: asStr(ro.title) || asStr(ro.name) || undefined,
          status: asStr(ro.status) || 'missing',
          score: asNum(ro.score) ?? asNum(ro.scoringScore),
          maxScore: asNum(ro.maxScore) ?? 100,
          points: asNum(ro.points) ?? undefined,
          maxPoints: asNum(ro.maxPoints) ?? undefined,
          ttftMs: asNum(ro.ttftMs),
          elapsedMs: asNum(ro.elapsedMs),
          durationMs: asNum(ro.durationMs) ?? asNum(ro.elapsedMs),
          promptTokens: asNum(ro.promptTokens) ?? asNum(usage?.prompt_tokens) ?? asNum(usage?.promptTokens),
          completionTokens:
            asNum(ro.completionTokens) ?? asNum(usage?.completion_tokens) ?? asNum(usage?.completionTokens),
          prompt: asStr(ro.prompt) || undefined,
          response: typeof ro.response === 'string' ? ro.response : undefined,
          reasoning: asStr(ro.reasoning) || asStr(ro.reasoningContent) || undefined,
          output: ro.output,
          trace: ro.trace,
          evaluation: ro.evaluation,
          upstreamSummary: asStr(ro.upstreamSummary) || undefined,
          note: asStr(ro.note) || undefined,
          checks: Array.isArray(ro.checks) ? (ro.checks as BenchLocalScenarioResult['checks']) : undefined,
          error: asStr(ro.error) || null,
          summary: asStr(ro.summary) || undefined,
          rawLog: typeof ro.rawLog === 'string' ? ro.rawLog : asStr(ro.raw_log) || undefined,
          requests: Array.isArray(ro.requests) ? ro.requests : undefined,
          toolCalls: ro.toolCalls,
          tokenUsage: ro.tokenUsage ?? ro.token_usage,
          errorKind: asStr(ro.errorKind) || undefined,
          requestTimeoutSeconds: asNum(ro.requestTimeoutSeconds),
        };
      });
      const sumRec = asRec(so.summary);
      const score = asNum(so.score) ?? asNum(sumRec?.totalScore);
      const scenarios = Array.isArray(so.scenarios) ? (so.scenarios as BenchLocalPackScenario[]) : [];
      return {
        id: sid,
        name: asStr(so.name) || sid,
        label: asStr(so.label) || asStr(so.name) || sid,
        sourceDigest: asStr(so.sourceDigest) || undefined,
        score,
        done: asNum(so.done) ?? results.length,
        total: asNum(so.total) ?? (scenarios.length || results.length),
        current: asStr(so.current),
        defaults: so.defaults,
        scenarios,
        results,
      };
    });
  }

  const flat = Array.isArray((detail as BenchLocalJobDetail).results)
    ? (detail as BenchLocalJobDetail).results!
    : [];
  const grouped = new Map<string, ExtendedScenarioResult[]>();
  for (const r of flat) {
    const pid = r.packId || 'default';
    if (!grouped.has(pid)) grouped.set(pid, []);
    grouped.get(pid)!.push(r as ExtendedScenarioResult);
  }
  return Array.from(grouped.entries()).map(([id, results]) => {
    const scored = results.map(packResultScore).filter((v): v is number => v !== null);
    return {
      id,
      name: id,
      label: id,
      score: scored.length ? scored.reduce((a, b) => a + b, 0) / scored.length : null,
      done: results.length,
      total: results.length,
      scenarios: [],
      results,
    };
  });
}

function overallScoreOf(detail: BenchLocalJobSummary | BenchLocalJobDetail | null | undefined): number | null {
  if (!detail) return null;
  const rec = detail as unknown as Record<string, unknown>;
  const direct = asNum(rec.overallScore) ?? asNum(rec.score);
  if (direct !== null) return direct;
  const suites = extractSuites(detail);
  const scores = suites.map((s) => s.score).filter((v): v is number => v !== null);
  if (scores.length > 0) return scores.reduce((a, b) => a + b, 0) / scores.length;
  return null;
}

function packScoreInJob(job: BenchLocalJobSummary | BenchLocalJobDetail | null | undefined, packId: string): number | null {
  if (!job) return null;
  const mapScore = asNum(job.packScores?.[packId]);
  const suite = extractSuites(job).find((s) => s.id === packId);
  return suite?.score ?? mapScore ?? null;
}

function reportLabel(job: BenchLocalJobSummary | BenchLocalJobDetail | null | undefined): string {
  if (!job) return '未命名记录';
  const name = asStr(job.name) || asStr(job.label);
  if (name) return name;
  const model = job.model?.name || job.model?.profileName;
  const opt = asRec(job.options);
  const presetName = asStr(opt?.presetName) || '默认';
  return [model, presetName, fmtTs(job.created ?? job.createdAt)].filter(Boolean).join(' · ') || job.id.slice(0, 8);
}

function thinkingBadge(job: BenchLocalJobSummary | BenchLocalJobDetail | null | undefined): string {
  const o = asRec(job?.options);
  if (o?.thinking === 'off' || job?.thinking === false || job?.thinking === 'off') {
    return `思考 ${THINKING_TIER_LABELS.off}`;
  }
  if (o?.thinking !== 'on' && job?.thinking !== true && job?.thinking !== 'on') return '思考 默认';
  const gen = asRec(o?.generation);
  const optEff = asStr(o?.effort);
  const budget = asNum(gen?.thinking_token_budget) ?? asNum(o?.thinking_token_budget);
  const level =
    optEff === 'custom'
      ? 'custom'
      : budget !== null
        ? Object.keys(BUDGET_PRESETS).find((k) => BUDGET_PRESETS[k] === budget) || 'custom'
        : asStr(gen?.reasoning_effort) || optEff;
  const map: Record<string, string> = {
    low: THINKING_TIER_LABELS.low,
    medium: THINKING_TIER_LABELS.medium,
    high: THINKING_TIER_LABELS.high,
    xhigh: THINKING_TIER_LABELS.xhigh,
    custom: budget !== null ? `自定义 (${budget})` : '自定义',
  };
  return `思考 ${level && map[level] ? map[level] : '开启'}`;
}

function optionLabel(job: BenchLocalJobSummary): string {
  const score = overallScoreOf(job);
  const parts = [
    job.name || job.label || job.id.slice(0, 8),
    job.model?.name || '—',
    score !== null ? `${score.toFixed(1)}分` : `${job.done ?? 0}/${job.total ?? 0}`,
    fmtTs(job.created ?? job.createdAt),
  ];
  if (job.source === 'imported') parts.push('导入');
  if (job.partialTest) parts.push('单题复测');
  return parts.filter(Boolean).join(' · ');
}

function comparabilityNotes(rows: Array<BenchLocalJobSummary | BenchLocalJobDetail>): string {
  if (rows.length < 2) return '';
  const first = rows[0];
  const firstSuites = extractSuites(first);
  const firstSel = first.selection || [];
  const notes = new Set<string>();
  for (const other of rows.slice(1)) {
    if (other.source === 'imported' || first.source === 'imported') notes.add('含导入记录');
    if (other.model?.name && first.model?.name && other.model.name !== first.model.name) {
      notes.add('模型不同');
    }
    if (other.protocol && first.protocol && other.protocol !== first.protocol) {
      notes.add('评测协议不同');
    }
    const otherSuites = extractSuites(other);
    if (
      otherSuites.some((os) =>
        firstSuites.some((fs) => fs.id === os.id && os.sourceDigest && fs.sourceDigest && os.sourceDigest !== fs.sourceDigest),
      )
    ) {
      notes.add('题库或评分版本不同');
    }
    if (
      other.options &&
      first.options &&
      JSON.stringify(canonical(other.options)) !== JSON.stringify(canonical(first.options))
    ) {
      notes.add('参数方案不同');
    }
    const otherRec = other as unknown as Record<string, unknown>;
    const firstRec = first as unknown as Record<string, unknown>;
    const otherSel = other.selection || [];
    if (
      otherRec.fixtureId &&
      firstRec.fixtureId &&
      otherRec.fixtureId !== firstRec.fixtureId &&
      otherSel.includes('promptauthority-15') &&
      firstSel.includes('promptauthority-15')
    ) {
      notes.add('权限测试变量不同');
    }
  }
  return Array.from(notes).join(' · ');
}

function computeResumeInfo(
  record: BenchLocalJobSummary | BenchLocalJobDetail | null | undefined,
  suites: NormalizedSuite[],
  packs: BenchLocalPack[],
): ResumePlanInfo | null {
  if (!record || record.source === 'imported') return null;
  const st = (record.state || '').toLowerCase();
  if (st !== 'interrupted' && st !== 'failed' && st !== 'cancelled') return null;

  const summaryDone = typeof record.done === 'number' && record.done >= 0 ? record.done : 0;
  const summaryTotal =
    typeof record.total === 'number' && record.total > 0
      ? record.total
      : typeof record.totalCases === 'number' && record.totalCases > 0
        ? record.totalCases
        : 0;

  if (suites.length > 0) {
    let completed = 0;
    let total = 0;
    let errorOrCancelled = 0;
    let hasDetailedResults = false;

    for (const suite of suites) {
      const pack = packs.find((p) => p.id === suite.id);
      const suiteExpected =
        suite.total > 0
          ? suite.total
          : suite.scenarios.length > 0
            ? suite.scenarios.length
            : pack
              ? packCountOf(pack)
              : suite.results.length;
      total += suiteExpected;

      if (suite.results.length > 0) {
        hasDetailedResults = true;
        for (const r of suite.results) {
          const raw = (r.status || '').toLowerCase();
          const norm = normalizeStatusKey(raw);
          if (norm === 'pass' || norm === 'partial' || norm === 'fail') {
            completed += 1;
          } else if (norm === 'error' || raw === 'cancelled' || raw === 'interrupted') {
            errorOrCancelled += 1;
          }
        }
      } else if (typeof suite.done === 'number' && suite.done > 0) {
        completed += Math.min(suiteExpected, suite.done);
      }
    }

    if (Array.isArray(record.selection) && record.selection.length > 0) {
      const seenSuiteIds = new Set(suites.map((s) => s.id));
      for (const pid of record.selection) {
        if (!seenSuiteIds.has(pid)) {
          const pack = packs.find((p) => p.id === pid);
          if (pack) total += packCountOf(pack);
        }
      }
    }

    if (summaryTotal > total) total = summaryTotal;
    if (!hasDetailedResults && summaryDone > completed) {
      completed = Math.min(total || summaryDone, summaryDone);
    }

    const remaining = Math.max(0, total - completed);
    if (remaining <= 0 && errorOrCancelled <= 0 && !(summaryTotal > 0 && summaryDone < summaryTotal)) {
      return null;
    }
    return {
      runId: record.id,
      completed,
      total: total || summaryTotal,
      remaining: Math.max(remaining, errorOrCancelled),
      errorOrCancelled,
    };
  }

  let fallbackTotal = summaryTotal;
  if (fallbackTotal <= 0 && Array.isArray(record.selection) && record.selection.length > 0) {
    fallbackTotal = record.selection.reduce((acc, pid) => {
      const p = packs.find((x) => x.id === pid);
      return acc + (p ? packCountOf(p) : 0);
    }, 0);
  }
  if (fallbackTotal > 0 && summaryDone < fallbackTotal) {
    return {
      runId: record.id,
      completed: summaryDone,
      total: fallbackTotal,
      remaining: fallbackTotal - summaryDone,
      errorOrCancelled: 0,
    };
  }
  if (st === 'failed' && fallbackTotal > 0) {
    const passed = typeof record.passedCases === 'number' ? record.passedCases : summaryDone;
    const estCompleted = Math.min(fallbackTotal, passed);
    return {
      runId: record.id,
      completed: estCompleted,
      total: fallbackTotal,
      remaining: Math.max(1, fallbackTotal - estCompleted),
      errorOrCancelled: 1,
    };
  }
  return null;
}

function applyBenchEventToDetail(
  prev: BenchLocalJobDetail | undefined,
  summaryFallback: BenchLocalJobSummary | undefined,
  ev: BenchLocalLiveEvent,
  packs: BenchLocalPack[],
): BenchLocalJobDetail {
  const base: BenchLocalJobDetail = prev
    ? { ...prev }
    : summaryFallback
      ? { ...summaryFallback }
      : { id: ev.runId, state: ev.state || 'running', suites: [] };

  if (ev.state) {
    base.state = ev.state;
  } else if (
    ev.event === 'run_started' ||
    ev.event === 'suite_started' ||
    ev.event === 'case_started' ||
    ev.event === 'case_heartbeat'
  ) {
    base.state = 'running';
  }
  if (typeof ev.done === 'number') base.done = ev.done;
  if (typeof ev.total === 'number') base.total = ev.total;
  if (typeof ev.overallScore === 'number') {
    base.overallScore = ev.overallScore;
    base.score = ev.overallScore;
  }
  if (ev.error !== undefined) base.error = ev.error;
  if (typeof ev.updatedAt === 'number') base.updated = ev.updatedAt;

  const rawSuites = Array.isArray(base.suites) ? [...base.suites] : [];

  if (ev.packId) {
    const packMeta = packs.find((p) => p.id === ev.packId);
    let suiteIdx = rawSuites.findIndex((s) => {
      const rec = s as unknown as Record<string, unknown>;
      return (asStr(rec.id) || asStr(rec.name)) === ev.packId;
    });
    if (suiteIdx < 0) {
      rawSuites.push({
        id: ev.packId,
        name: packMeta?.name || ev.packId,
        label: packMeta ? packLabelOf(packMeta) : ev.packId,
        score: null,
        done: 0,
        total: packMeta ? packCountOf(packMeta) : 0,
        results: [],
      });
      suiteIdx = rawSuites.length - 1;
    }

    const suiteRec = {
      ...(rawSuites[suiteIdx] as unknown as Record<string, unknown>),
    };
    const suiteResults: Array<Record<string, unknown>> = Array.isArray(suiteRec.results)
      ? suiteRec.results.map((r) => ({ ...(asRec(r) || {}) }))
      : [];

    if (ev.event === 'suite_started') {
      for (let i = 0; i < rawSuites.length; i += 1) {
        if (i === suiteIdx) continue;
        const other = rawSuites[i] as unknown as Record<string, unknown>;
        if (other && other.current) {
          rawSuites[i] = { ...other, current: null } as NonNullable<BenchLocalJobSummary['suites']>[number];
        }
      }
      suiteRec.current = ev.scenarioId || null;
    } else if (ev.event === 'case_started' || ev.event === 'case_heartbeat') {
      if (ev.scenarioId) {
        suiteRec.current = ev.scenarioId;
        const rIdx = suiteResults.findIndex(
          (r) => (asStr(r.scenarioId) || asStr(r.id)) === ev.scenarioId,
        );
        if (rIdx >= 0) {
          const curRes = { ...suiteResults[rIdx] };
          if (ev.event === 'case_started') {
            curRes.status = 'running';
            curRes.error = null;
            delete curRes.errorKind;
          }
          if (typeof ev.elapsedMs === 'number') curRes.durationMs = ev.elapsedMs;
          if (typeof ev.ttftMs === 'number') curRes.ttftMs = ev.ttftMs;
          if (typeof ev.liveTokens === 'number') curRes.completionTokens = ev.liveTokens;
          suiteResults[rIdx] = curRes;
        } else if (ev.event === 'case_started') {
          suiteResults.push({
            scenarioId: ev.scenarioId,
            packId: ev.packId,
            status: 'running',
            durationMs: ev.elapsedMs ?? null,
            ttftMs: ev.ttftMs ?? null,
            completionTokens: ev.liveTokens ?? null,
          });
        }
      }
    } else if (ev.event === 'case_done' && ev.scenarioId) {
      if (asStr(suiteRec.current) === ev.scenarioId) {
        suiteRec.current = null;
      }
      const rIdx = suiteResults.findIndex(
        (r) => (asStr(r.scenarioId) || asStr(r.id)) === ev.scenarioId,
      );
      const prevRes = rIdx >= 0 ? suiteResults[rIdx] : {};
      const resolvedScore =
        typeof ev.score === 'number'
          ? ev.score
          : typeof ev.scoringScore === 'number'
            ? ev.scoringScore
            : asNum(prevRes.score);
      const updatedRes: Record<string, unknown> = {
        ...prevRes,
        scenarioId: ev.scenarioId,
        packId: ev.packId,
        status: ev.status || asStr(prevRes.status) || 'pass',
        score: resolvedScore,
      };
      if (typeof ev.scoringScore === 'number') updatedRes.scoringScore = ev.scoringScore;
      if (typeof ev.durationMs === 'number' || typeof ev.elapsedMs === 'number') {
        updatedRes.durationMs = ev.durationMs ?? ev.elapsedMs;
        updatedRes.elapsedMs = ev.elapsedMs ?? ev.durationMs;
      }
      if (typeof ev.ttftMs === 'number') updatedRes.ttftMs = ev.ttftMs;
      if (typeof ev.promptTokens === 'number') updatedRes.promptTokens = ev.promptTokens;
      if (typeof ev.completionTokens === 'number') {
        updatedRes.completionTokens = ev.completionTokens;
      } else if (typeof ev.liveTokens === 'number') {
        updatedRes.completionTokens = ev.liveTokens;
      }
      if (typeof ev.attempts === 'number') updatedRes.attempts = ev.attempts;
      if (ev.errorKind) updatedRes.errorKind = ev.errorKind;
      else if (ev.status && ev.status !== 'error') delete updatedRes.errorKind;
      if (typeof ev.summary === 'string') updatedRes.summary = ev.summary;
      if (typeof ev.note === 'string') updatedRes.note = ev.note;
      if (ev.error !== undefined) updatedRes.error = ev.error;
      else if (ev.status && ev.status !== 'error') updatedRes.error = null;

      if (rIdx >= 0) suiteResults[rIdx] = updatedRes;
      else suiteResults.push(updatedRes);

      const doneInSuite = suiteResults.filter((r) => {
        const st = (asStr(r.status) || '').toLowerCase();
        const k = normalizeStatusKey(st);
        return k !== 'missing' && k !== 'running' && st !== 'cancelled';
      }).length;
      suiteRec.done = doneInSuite;

      const scoredVals = suiteResults
        .map((r) => {
          const st = (asStr(r.status) || '').toLowerCase();
          if (st === 'cancelled' || st === 'running' || st === 'missing') return null;
          return asNum(r.score) ?? asNum(r.scoringScore);
        })
        .filter((v): v is number => v !== null);
      if (scoredVals.length > 0) {
        const liveSuiteScore = scoredVals.reduce((a, b) => a + b, 0) / scoredVals.length;
        suiteRec.score = liveSuiteScore;
        base.packScores = { ...(base.packScores || {}), [ev.packId]: liveSuiteScore };
      }
    } else if (ev.event === 'suite_done') {
      suiteRec.current = null;
      if (typeof ev.score === 'number') {
        suiteRec.score = ev.score;
        base.packScores = { ...(base.packScores || {}), [ev.packId]: ev.score };
      }
    }

    suiteRec.results = suiteResults;
    rawSuites[suiteIdx] = suiteRec as NonNullable<BenchLocalJobSummary['suites']>[number];
  }

  if (ev.event === 'run_done') {
    for (let i = 0; i < rawSuites.length; i += 1) {
      const sr = { ...(rawSuites[i] as unknown as Record<string, unknown>), current: null };
      rawSuites[i] = sr as NonNullable<BenchLocalJobSummary['suites']>[number];
    }
  }

  base.suites = rawSuites;
  return base;
}

function buildRepairPlan(
  record: BenchLocalJobDetail | null | undefined,
  packs: BenchLocalPack[],
): { packIds: string[]; scenarioSelection: Record<string, string[]>; options: Record<string, unknown>; count: number } | null {
  if (!record || record.source === 'imported' || record.partialTest) return null;
  const st = (record.state || '').toLowerCase();
  const suites = extractSuites(record);
  if (suites.length === 0) return null;
  const scenarioSelection: Record<string, string[]> = {};
  for (const suite of suites) {
    const pack = packs.find((p) => p.id === suite.id);
    if (pack && suite.sourceDigest && pack.sourceDigest && pack.sourceDigest !== suite.sourceDigest) {
      return null;
    }
    const metaList = suite.scenarios.length > 0 ? suite.scenarios : pack?.scenarios || [];
    const resultsMap = new Map(suite.results.map((r) => [r.scenarioId, r]));
    const ids: string[] = [];
    if (metaList.length > 0) {
      for (const m of metaList) {
        const r = resultsMap.get(m.id);
        const rst = (r?.status || '').toLowerCase();
        if (!r || rst === 'error' || rst === 'cancelled' || rst === 'missing') {
          ids.push(m.id);
        }
      }
    } else {
      for (const r of suite.results) {
        const rst = (r.status || '').toLowerCase();
        if (rst === 'error' || rst === 'cancelled' || rst === 'missing') {
          ids.push(r.scenarioId);
        }
      }
    }
    if (ids.length > 0) scenarioSelection[suite.id] = ids;
  }
  const packIds = Object.keys(scenarioSelection);
  const count = Object.values(scenarioSelection).reduce((a, b) => a + b.length, 0);
  if (packIds.length === 0 || count === 0) return null;
  if (!['cancelled', 'interrupted', 'failed', 'partial'].includes(st) && count === 0) return null;
  const opts = asRec(record.options) || {};
  const gen = asRec(opts.generation) || {};
  const mergedOpts: Record<string, unknown> = {
    ...gen,
  };
  for (const k of ['thinking', 'effort', 'presetName', 'samplingSource', 'modelCardRevision']) {
    if (opts[k] !== undefined) mergedOpts[k] = opts[k];
  }
  return { packIds, scenarioSelection, options: mergedOpts, count };
}

function downloadBlob(content: string, filename: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

// 9-Axis SVG Radar Chart — NEVER plots missing/untested axes as 0!
const RadarChart: React.FC<{
  axes: Array<{ id: string; label: string }>;
  runs: Array<{ id: string; label: string; color: string; dash?: string; scores: Record<string, number | null> }>;
}> = ({ axes, runs }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const size = 372;
  const cx = 186;
  const cy = 186;
  const radius = 104;
  const labelRadius = 130;

  if (axes.length < 3) {
    return (
      <div className="empty-state" style={{ padding: 28, minHeight: 240 }}>
        至少选择 3 个评测项目后显示能力雷达图。
      </div>
    );
  }

  const n = axes.length;
  const angleOf = (i: number) => (Math.PI * 2 * i) / n - Math.PI / 2;
  const ptOf = (i: number, val: number) => {
    const r = (Math.min(100, Math.max(0, val)) / 100) * radius;
    const a = angleOf(i);
    return [cx + Math.cos(a) * r, cy + Math.sin(a) * r] as const;
  };
  const tickAngle = -Math.PI / 2 + Math.PI / Math.max(n, 3);

  const rings = [20, 40, 60, 80, 100];
  const hoveredAxis = hoverIdx !== null ? axes[hoverIdx] : null;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 10, alignItems: 'center', position: 'relative' }}>
      <svg
        viewBox={`-28 0 ${size + 56} ${size}`}
        style={{ width: '100%', maxWidth: 420, height: 'auto', display: 'block' }}
        aria-label={`${axes.length} 项能力雷达图，范围 0 至 100 分，缺测不计零分`}
      >
        <title>每个测试项目使用原题包 0–100 分，缺测不计零分</title>
        {rings.map((rv) => {
          const pts = axes.map((_, i) => ptOf(i, rv).join(',')).join(' ');
          const tickR = (rv / 100) * radius;
          const tickX = cx + Math.cos(tickAngle) * tickR;
          const tickY = cy + Math.sin(tickAngle) * tickR;
          return (
            <g key={rv}>
              <polygon
                points={pts}
                fill="none"
                stroke="var(--border-hairline)"
                strokeWidth="1"
                strokeDasharray={rv === 100 ? undefined : '3 3'}
              />
              <text
                x={tickX}
                y={tickY + 3}
                textAnchor="middle"
                fill="var(--text-muted)"
                fontSize="10"
                opacity="0.65"
                fontFamily="var(--font-mono)"
              >
                {rv}
              </text>
            </g>
          );
        })}

        {axes.map((ax, i) => {
          const [tx, ty] = ptOf(i, 100);
          const a = angleOf(i);
          const lx = cx + Math.cos(a) * labelRadius;
          const ly = cy + Math.sin(a) * labelRadius;
          const anchor = lx < cx - 10 ? 'end' : lx > cx + 10 ? 'start' : 'middle';
          const short = ax.label.length > 8 ? `${ax.label.slice(0, 7)}…` : ax.label;
          return (
            <g
              key={ax.id}
              onMouseEnter={() => setHoverIdx(i)}
              onMouseLeave={() => setHoverIdx(null)}
              style={{ cursor: 'pointer' }}
            >
              <line
                x1={cx}
                y1={cy}
                x2={tx}
                y2={ty}
                stroke={hoverIdx === i ? 'var(--border-strong)' : 'var(--border-hairline)'}
                strokeWidth="1"
              />
              <text
                x={lx}
                y={ly + 4}
                textAnchor={anchor}
                fill={hoverIdx === i ? 'var(--text-primary)' : 'var(--text-secondary)'}
                fontSize="12"
                fontWeight={hoverIdx === i ? 600 : 400}
              >
                {short}
              </text>
            </g>
          );
        })}

        {runs.map((run, rIdx) => {
          const pts = axes.map((ax, i) => {
            const v = run.scores[ax.id];
            return typeof v === 'number' && Number.isFinite(v) ? ptOf(i, v) : null;
          });
          const allTested = pts.every(Boolean);

          return (
            <g key={run.id}>
              {allTested ? (
                <polygon
                  points={(pts as ReadonlyArray<readonly [number, number]>).map((p) => p.join(',')).join(' ')}
                  fill={run.color}
                  fillOpacity={rIdx === 0 ? '0.12' : '0.06'}
                  stroke={run.color}
                  strokeWidth="2"
                  strokeDasharray={run.dash}
                />
              ) : (
                // Omit missing vertices: only connect adjacent tested axes
                pts.map((p, i) => {
                  const next = pts[(i + 1) % n];
                  if (!p || !next) return null;
                  return (
                    <line
                      key={`${run.id}-seg-${i}`}
                      x1={p[0]}
                      y1={p[1]}
                      x2={next[0]}
                      y2={next[1]}
                      stroke={run.color}
                      strokeWidth="2"
                      strokeDasharray={run.dash}
                    />
                  );
                })
              )}

              {pts.map((p, i) => {
                if (!p) return null;
                const val = run.scores[axes[i].id]!;
                const tooltip = `${run.label} · ${axes[i].label} ${val.toFixed(1)}分`;
                if (rIdx === 1) {
                  return (
                    <rect
                      key={`${run.id}-pt-${i}`}
                      x={p[0] - 3.5}
                      y={p[1] - 3.5}
                      width="7"
                      height="7"
                      fill={run.color}
                      stroke="var(--bg-surface)"
                      strokeWidth="1.2"
                      onMouseEnter={() => setHoverIdx(i)}
                      onMouseLeave={() => setHoverIdx(null)}
                      style={{ cursor: 'pointer' }}
                    >
                      <title>{tooltip}</title>
                    </rect>
                  );
                }
                if (rIdx === 2) {
                  return (
                    <polygon
                      key={`${run.id}-pt-${i}`}
                      points={`${p[0]},${p[1] - 4.5} ${p[0] + 4.5},${p[1]} ${p[0]},${p[1] + 4.5} ${p[0] - 4.5},${p[1]}`}
                      fill={run.color}
                      stroke="var(--bg-surface)"
                      strokeWidth="1.2"
                      onMouseEnter={() => setHoverIdx(i)}
                      onMouseLeave={() => setHoverIdx(null)}
                      style={{ cursor: 'pointer' }}
                    >
                      <title>{tooltip}</title>
                    </polygon>
                  );
                }
                return (
                  <circle
                    key={`${run.id}-pt-${i}`}
                    cx={p[0]}
                    cy={p[1]}
                    r={hoverIdx === i ? 5 : 3.5}
                    fill={run.color}
                    stroke="var(--bg-surface)"
                    strokeWidth="1.2"
                    onMouseEnter={() => setHoverIdx(i)}
                    onMouseLeave={() => setHoverIdx(null)}
                    style={{ cursor: 'pointer' }}
                  >
                    <title>{tooltip}</title>
                  </circle>
                );
              })}
            </g>
          );
        })}

        {runs.length === 0 && (
          <text x={cx} y={cy + 4} textAnchor="middle" fill="var(--text-muted)" fontSize="12">
            开始评测后显示雷达图
          </text>
        )}
      </svg>

      {hoveredAxis && (
        <div
          style={{
            position: 'absolute',
            top: 4,
            right: 4,
            padding: '7px 10px',
            borderRadius: 'var(--r-sm)',
            background: 'var(--bg-elevated)',
            border: '1px solid var(--border-strong)',
            boxShadow: 'var(--shadow-popover)',
            fontSize: 'var(--text-xs)',
            pointerEvents: 'none',
            minWidth: 148,
          }}
        >
          <div style={{ fontWeight: 600, marginBottom: 4 }}>{hoveredAxis.label}</div>
          {runs.map((r) => {
            const v = r.scores[hoveredAxis.id];
            return (
              <div key={r.id} style={{ display: 'flex', justifyContent: 'space-between', gap: 10 }}>
                <span
                  style={{ color: r.color, maxWidth: 230, wordBreak: 'break-word' }}
                  title={r.label}
                >
                  {r.label}
                </span>
                <span className="mono tnum" style={{ flexShrink: 0 }}>
                  {typeof v === 'number' ? v.toFixed(1) : '缺测'}
                </span>
              </div>
            );
          })}
        </div>
      )}

      {runs.length > 0 && (
        <div className="bl-radar-legend" data-testid="benchlocal-radar-legend">
          {runs.map((r, i) => {
            const slotLabel = i === 0 ? '当前' : i === 1 ? '对照一' : '对照二';
            return (
              <span
                key={r.id}
                className="chip bl-radar-legend-chip"
                style={{ borderColor: r.color }}
                title={r.label}
              >
                <svg
                  width="20"
                  height="8"
                  viewBox="0 0 20 8"
                  aria-hidden="true"
                  className="bl-radar-legend-svg"
                >
                  <line
                    x1="0"
                    y1="4"
                    x2="20"
                    y2="4"
                    stroke={r.color}
                    strokeWidth="2.5"
                    strokeDasharray={r.dash}
                  />
                </svg>
                <span>
                  {slotLabel}：{r.label}
                </span>
              </span>
            );
          })}
        </div>
      )}
    </div>
  );
};

export const BenchLocalPanel: React.FC = () => {
  const app = useApp();
  const { isAdmin, sseConnected, toast, refreshAuth } = app;
  const appRec = app as unknown as Record<string, unknown>;
  const subscribeBenchLocalEvents =
    typeof appRec.subscribeBenchLocalEvents === 'function'
      ? (appRec.subscribeBenchLocalEvents as (cb: (ev: BenchLocalLiveEvent) => void) => () => void)
      : null;
  const contextAuthExpired = Boolean(appRec.authExpired);

  const [state, setState] = useState<BenchLocalState | null>(null);
  const [loading, setLoading] = useState(false);
  const [localAuthExpired, setAuthExpired] = useState(false);
  const authExpired = localAuthExpired || contextAuthExpired;
  const [reloginBusy, setReloginBusy] = useState(false);
  const [runName, setRunName] = useState('');
  const [selectedPacks, setSelectedPacks] = useState<string[]>([]);
  const [selectionInit, setSelectionInit] = useState(false);
  const [packsExpanded, setPacksExpanded] = useState(true);
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const [thinkingMode, setThinkingMode] = useState<'default' | 'off' | 'on'>('on');
  const [thinkingEffort, setThinkingEffort] = useState<BenchLocalEffortValue>('high');
  const [samplingSource, setSamplingSource] = useState<'auto' | 'pack'>('auto');
  const [selectedPresetKey, setSelectedPresetKey] = useState<string>('default');
  const [presetNameInput, setPresetNameInput] = useState('');
  const [samplingForm, setSamplingForm] = useState<SamplingForm>(EMPTY_SAMPLING_FORM);
  const [busyStart, setBusyStart] = useState(false);
  const [busyResume, setBusyResume] = useState(false);
  const [busyPreset, setBusyPreset] = useState(false);

  // Live SSE delta streaming state (lossless FIFO subscriber eliminates React 18 batching drops)
  const [liveProgress, setLiveProgress] = useState<LiveCaseProgress | null>(null);
  const [liveClockNow, setLiveClockNow] = useState<number>(() => Date.now());

  // 3-dropdown history & comparison state
  const [currentId, setCurrentId] = useState<string>('');
  const [compareOneId, setCompareOneId] = useState<string>('');
  const [compareTwoId, setCompareTwoId] = useState<string>('');
  const [detailsMap, setDetailsMap] = useState<Record<string, BenchLocalJobDetail>>({});

  // Rename, export, delete state
  const [renaming, setRenaming] = useState(false);
  const [renameText, setRenameText] = useState('');
  const [exportFormat, setExportFormat] = useState<'json' | 'detailed' | 'csv'>('json');
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [deleteBusy, setDeleteBusy] = useState(false);

  // Diagnostic drawer + bounded LRU (16) on-demand lazy case trace state
  const [drawerCase, setDrawerCase] = useState<{
    packId: string;
    scenarioId: string;
  } | null>(null);
  const [caseTraceView, setCaseTraceView] = useState<{
    key: string;
    loading: boolean;
    error: string | null;
    data: Partial<ExtendedScenarioResult> | null;
  }>({ key: '', loading: false, error: null, data: null });
  const [caseTraceReloadSeq, setCaseTraceReloadSeq] = useState(0);

  const importInputRef = useRef<HTMLInputElement | null>(null);
  const autoCollapsedForRunRef = useRef<string | null>(null);
  const thinkingTouchedRef = useRef(false);
  const prevBenchModelKeyRef = useRef<string>('');
  const selectionInitRef = useRef(false);
  const stateReqSeqRef = useRef(0);
  const detailReqSeqRef = useRef<Record<string, number>>({});
  const pendingBenchEventsRef = useRef<BenchLocalLiveEvent[]>([]);
  const flushScheduledRef = useRef(false);
  const reconcileTimerRef = useRef<number | null>(null);
  const caseTraceCacheRef = useRef<Map<string, Partial<ExtendedScenarioResult>>>(new Map());
  const attemptedCompareIdsRef = useRef<Set<string>>(new Set());
  const prevCompareOneRef = useRef<string>('');
  const prevCompareTwoRef = useRef<string>('');
  const stateRef = useRef<BenchLocalState | null>(null);
  stateRef.current = state;
  const detailsMapRef = useRef<Record<string, BenchLocalJobDetail>>(detailsMap);
  detailsMapRef.current = detailsMap;

  const packs: BenchLocalPack[] = useMemo(() => {
    if (!state) return [];
    if (Array.isArray(state.packs) && state.packs.length > 0) return state.packs;
    return state.catalog?.packs || [];
  }, [state]);

  const capabilities: BenchLocalThinkingCapabilities | null = useMemo(() => {
    if (!state) return null;
    return state.currentModel?.capabilities || state.capabilities || null;
  }, [state]);

  const maxSupportedEffort = useMemo(
    () => getMaxSupportedEffort(capabilities),
    [capabilities],
  );
  const supportedEfforts = useMemo(
    () => getSupportedBenchEfforts(capabilities),
    [capabilities],
  );
  const canToggleThinking = !capabilities || capabilities.toggle !== false;
  const canCustomBudget = Boolean(capabilities?.budget);

  // Default automatically on initial load & model switch (guarded by thinkingTouchedRef)
  // to `thinkingMode = 'on'` + `thinkingEffort = getMaxSupportedEffort(capabilities)`.
  useEffect(() => {
    if (!state || !capabilities) return;
    const modelKey =
      state.currentModel?.profileId ||
      state.currentModel?.modelName ||
      state.currentModel?.arch ||
      (capabilities.parser ? `parser:${capabilities.parser}` : 'cap-loaded');
    const modelChanged =
      prevBenchModelKeyRef.current !== '' && prevBenchModelKeyRef.current !== modelKey;
    if (modelChanged) {
      thinkingTouchedRef.current = false;
    }
    prevBenchModelKeyRef.current = modelKey;

    if (!thinkingTouchedRef.current) {
      if (capabilities.toggle !== false && maxSupportedEffort !== 'default') {
        setThinkingMode('on');
        setThinkingEffort(maxSupportedEffort);
      } else {
        setThinkingMode('default');
        setThinkingEffort('default');
      }
      return;
    }

    // Clamp stale manual selection if current model no longer supports it
    if (capabilities.toggle === false) {
      setThinkingMode('default');
      setThinkingEffort('default');
    } else if (thinkingMode === 'on') {
      if (thinkingEffort === 'custom' && !capabilities.budget) {
        setThinkingEffort(maxSupportedEffort);
      } else if (
        thinkingEffort !== 'default' &&
        thinkingEffort !== 'custom' &&
        !supportedEfforts.includes(thinkingEffort as 'low' | 'medium' | 'high' | 'xhigh')
      ) {
        setThinkingEffort(maxSupportedEffort);
      }
    }
  }, [
    state,
    capabilities,
    maxSupportedEffort,
    supportedEfforts,
    thinkingMode,
    thinkingEffort,
  ]);

  const unifiedThinkingValue = useMemo<string>(() => {
    if (!canToggleThinking || thinkingMode === 'default') return 'default';
    if (thinkingMode === 'off') return 'off';
    if (thinkingEffort === 'custom' && canCustomBudget) return 'custom';
    if (
      thinkingEffort === 'low' ||
      thinkingEffort === 'medium' ||
      thinkingEffort === 'high' ||
      thinkingEffort === 'xhigh'
    ) {
      if (supportedEfforts.includes(thinkingEffort)) return thinkingEffort;
    }
    return maxSupportedEffort !== 'default' ? maxSupportedEffort : 'default';
  }, [
    canToggleThinking,
    thinkingMode,
    thinkingEffort,
    canCustomBudget,
    supportedEfforts,
    maxSupportedEffort,
  ]);

  const modelCard = useMemo(() => asRec(capabilities?.modelCard), [capabilities]);

  const customPresets: BenchLocalPreset[] = state?.presets || [];
  const builtinPresets: BenchLocalPreset[] = state?.defaultPresets || [];

  const applyLoadedState = useCallback((data: BenchLocalState) => {
    setState(data);
    const loadedPacks =
      Array.isArray(data.packs) && data.packs.length > 0
        ? data.packs
        : data.catalog?.packs || [];
    if (!selectionInitRef.current && loadedPacks.length > 0) {
      selectionInitRef.current = true;
      let savedIds: string[] | null = null;
      try {
        const prefs = JSON.parse(
          localStorage.getItem(PREFS_KEY) || localStorage.getItem(PREFS_LEGACY_KEY) || 'null',
        ) as {
          selected?: string[];
          name?: string;
        } | null;
        if (Array.isArray(prefs?.selected)) {
          savedIds = loadedPacks.filter((p) => prefs!.selected!.includes(p.id)).map((p) => p.id);
        }
        if (typeof prefs?.name === 'string') setRunName(prefs.name.slice(0, 100));
      } catch {
        // ignore storage errors
      }
      setSelectedPacks(savedIds !== null ? savedIds : defaultPackIds(loadedPacks));
      setSelectionInit(true);
    }

    const jobs = data.jobs || [];
    setCurrentId((cur) => {
      if (cur && jobs.some((j) => j.id === cur)) return cur;
      try {
        const savedView = JSON.parse(
          localStorage.getItem(VIEW_KEY) || localStorage.getItem(VIEW_LEGACY_KEY) || 'null',
        ) as {
          currentId?: string;
          compareOneId?: string;
          compareTwoId?: string;
        } | null;
        if (savedView?.compareOneId && jobs.some((j) => j.id === savedView.compareOneId)) {
          setCompareOneId((prev) => prev || savedView.compareOneId!);
        }
        if (savedView?.compareTwoId && jobs.some((j) => j.id === savedView.compareTwoId)) {
          setCompareTwoId((prev) => prev || savedView.compareTwoId!);
        }
        if (savedView?.currentId && jobs.some((j) => j.id === savedView.currentId)) {
          return savedView.currentId;
        }
      } catch {
        // ignore
      }
      return data.activeId || jobs[0]?.id || '';
    });

    // Collapse pack grid cleanly to 1-line summary when a run begins
    if (data.activeId && autoCollapsedForRunRef.current !== data.activeId) {
      autoCollapsedForRunRef.current = data.activeId;
      setPacksExpanded(false);
    }
  }, []);

  const loadState = useCallback(async () => {
    if (!isAdmin) return;
    const seq = ++stateReqSeqRef.current;
    setLoading(true);
    try {
      const data = await api.getBenchLocal();
      if (seq !== stateReqSeqRef.current) return;
      setAuthExpired(false);
      applyLoadedState(data);
    } catch (err) {
      if (seq !== stateReqSeqRef.current) return;
      if (isUnauthorizedError(err)) {
        setAuthExpired(true);
        return;
      }
      toast(err instanceof Error ? err.message : '读取 BenchLocal 状态失败', 'error');
    } finally {
      if (seq === stateReqSeqRef.current) {
        setLoading(false);
      }
    }
  }, [isAdmin, applyLoadedState, toast]);

  const loadDetail = useCallback(async (id: string) => {
    if (!id) return;
    const seq = (detailReqSeqRef.current[id] || 0) + 1;
    detailReqSeqRef.current[id] = seq;
    try {
      const detail = await api.getBenchLocalResult(id);
      if (detailReqSeqRef.current[id] !== seq) return;
      setAuthExpired(false);
      setDetailsMap((prev) => ({ ...prev, [id]: detail }));
    } catch (err) {
      if (detailReqSeqRef.current[id] !== seq) return;
      if (isUnauthorizedError(err)) {
        attemptedCompareIdsRef.current.delete(id);
        setAuthExpired(true);
        return;
      }
      // ignore transient 404 if deleted or still initializing
    }
  }, []);

  // Initial state load on mount / admin ready (NO loadState on 1/s lastJobUpdate!)
  useEffect(() => {
    if (!isAdmin || authExpired) return;
    void loadState();
  }, [isAdmin, authExpired, loadState]);

  useEffect(() => {
    if (currentId && !authExpired) void loadDetail(currentId);
  }, [currentId, authExpired, loadDetail]);

  useEffect(() => {
    if (prevCompareOneRef.current !== compareOneId) {
      if (compareOneId) attemptedCompareIdsRef.current.delete(compareOneId);
      prevCompareOneRef.current = compareOneId;
    }
    if (prevCompareTwoRef.current !== compareTwoId) {
      if (compareTwoId) attemptedCompareIdsRef.current.delete(compareTwoId);
      prevCompareTwoRef.current = compareTwoId;
    }
    if (authExpired) return;
    if (
      compareOneId &&
      !detailsMap[compareOneId] &&
      !attemptedCompareIdsRef.current.has(compareOneId)
    ) {
      attemptedCompareIdsRef.current.add(compareOneId);
      void loadDetail(compareOneId);
    }
    if (
      compareTwoId &&
      !detailsMap[compareTwoId] &&
      !attemptedCompareIdsRef.current.has(compareTwoId)
    ) {
      attemptedCompareIdsRef.current.add(compareTwoId);
      void loadDetail(compareTwoId);
    }
  }, [compareOneId, compareTwoId, detailsMap, authExpired, loadDetail]);

  const packsRef = useRef<BenchLocalPack[]>(packs);
  packsRef.current = packs;
  const authExpiredRef = useRef(authExpired);
  authExpiredRef.current = authExpired;
  const loadStateRef = useRef(loadState);
  loadStateRef.current = loadState;
  const loadDetailRef = useRef(loadDetail);
  loadDetailRef.current = loadDetail;

  const scheduleReconcileDetail = useCallback((runId: string) => {
    if (authExpiredRef.current || !runId) return;
    if (reconcileTimerRef.current !== null) return;
    reconcileTimerRef.current = window.setTimeout(() => {
      reconcileTimerRef.current = null;
      if (!authExpiredRef.current) {
        void loadDetailRef.current(runId);
      }
    }, 600);
  }, []);

  const flushPendingBenchEvents = useCallback(() => {
    flushScheduledRef.current = false;
    const batch = pendingBenchEventsRef.current.splice(0);
    if (batch.length === 0) return;

    const now = Date.now();
    const curPacks = packsRef.current;

    // 1. Update live streaming progress indicator in exact FIFO arrival order
    let touchedClock = false;
    for (const ev of batch) {
      if (
        ev.event === 'run_started' ||
        ev.event === 'suite_started' ||
        ev.event === 'case_started' ||
        ev.event === 'case_heartbeat'
      ) {
        touchedClock = true;
      }
      if (ev.event === 'run_started' && autoCollapsedForRunRef.current !== ev.runId) {
        autoCollapsedForRunRef.current = ev.runId;
        setPacksExpanded(false);
        setCurrentId((cur) => cur || ev.runId);
      }
      if (ev.event === 'case_done' && ev.packId && ev.scenarioId) {
        caseTraceCacheRef.current.delete(`${ev.runId}::${ev.packId}::${ev.scenarioId}`);
      }
    }
    if (touchedClock) setLiveClockNow(now);

    setLiveProgress((initial) => {
      let cur = initial;
      for (const ev of batch) {
        const kind = ev.event;
        const runId = ev.runId;
        if (kind === 'run_started') {
          cur = {
            runId,
            packId: ev.packId ?? null,
            scenarioId: ev.scenarioId ?? null,
            liveTokens: typeof ev.liveTokens === 'number' ? ev.liveTokens : null,
            baseElapsedMs: typeof ev.elapsedMs === 'number' ? ev.elapsedMs : null,
            anchorLocalMs: now,
            ttftMs: typeof ev.ttftMs === 'number' ? ev.ttftMs : null,
            attempts: typeof ev.attempts === 'number' ? ev.attempts : null,
          };
        } else if (kind === 'suite_started') {
          cur = {
            runId,
            packId: ev.packId ?? cur?.packId ?? null,
            scenarioId: ev.scenarioId ?? null,
            liveTokens: null,
            baseElapsedMs: null,
            anchorLocalMs: now,
            ttftMs: null,
            attempts: null,
          };
        } else if (kind === 'case_started') {
          cur = {
            runId,
            packId: ev.packId ?? cur?.packId ?? null,
            scenarioId: ev.scenarioId ?? null,
            liveTokens: typeof ev.liveTokens === 'number' ? ev.liveTokens : 0,
            baseElapsedMs: typeof ev.elapsedMs === 'number' ? ev.elapsedMs : 0,
            anchorLocalMs: now,
            ttftMs: typeof ev.ttftMs === 'number' ? ev.ttftMs : null,
            attempts: typeof ev.attempts === 'number' ? ev.attempts : null,
          };
        } else if (kind === 'case_heartbeat') {
          cur = {
            runId,
            packId: ev.packId ?? cur?.packId ?? null,
            scenarioId: ev.scenarioId ?? cur?.scenarioId ?? null,
            liveTokens:
              typeof ev.liveTokens === 'number' ? ev.liveTokens : (cur?.liveTokens ?? null),
            baseElapsedMs:
              typeof ev.elapsedMs === 'number'
                ? ev.elapsedMs
                : cur && cur.baseElapsedMs !== null
                  ? cur.baseElapsedMs + Math.max(0, now - cur.anchorLocalMs)
                  : 0,
            anchorLocalMs: now,
            ttftMs: typeof ev.ttftMs === 'number' ? ev.ttftMs : (cur?.ttftMs ?? null),
            attempts: typeof ev.attempts === 'number' ? ev.attempts : (cur?.attempts ?? null),
          };
        } else if (kind === 'case_done') {
          if (cur && cur.runId === runId && (!ev.scenarioId || !cur.scenarioId || cur.scenarioId === ev.scenarioId)) {
            cur = {
              ...cur,
              scenarioId: null,
              liveTokens: null,
              baseElapsedMs: null,
              anchorLocalMs: now,
              ttftMs: null,
              attempts: null,
            };
          }
        } else if (kind === 'suite_done') {
          if (cur && cur.runId === runId) {
            cur = {
              ...cur,
              packId: cur.packId === ev.packId ? null : cur.packId,
              scenarioId: null,
              liveTokens: null,
              baseElapsedMs: null,
              anchorLocalMs: now,
              ttftMs: null,
              attempts: null,
            };
          }
        } else if (kind === 'run_done') {
          if (cur?.runId === runId) cur = null;
        }
      }
      return cur;
    });

    // 2. Apply EVERY event in FIFO order to top-level state (`activeId` + `jobs` entry)
    setState((initial) => {
      if (!initial) return initial;
      let nextState = initial;
      for (const ev of batch) {
        const kind = ev.event;
        const runId = ev.runId;
        const terminal = kind === 'run_done' || (ev.state ? isTerminal(ev.state) : false);
        const nextActiveId = terminal
          ? nextState.activeId === runId
            ? null
            : nextState.activeId
          : kind === 'run_started' ||
              kind === 'suite_started' ||
              kind === 'case_started' ||
              kind === 'case_heartbeat'
            ? runId
            : nextState.activeId;

        let foundJob = false;
        const nextJobs = (nextState.jobs || []).map((job) => {
          if (job.id !== runId) return job;
          foundJob = true;
          const nextJob: BenchLocalJobSummary = { ...job };
          if (ev.state) {
            nextJob.state = ev.state;
          } else if (!terminal) {
            nextJob.state = 'running';
          }
          if (typeof ev.done === 'number') nextJob.done = ev.done;
          if (typeof ev.total === 'number') nextJob.total = ev.total;
          if (typeof ev.overallScore === 'number') {
            nextJob.overallScore = ev.overallScore;
            nextJob.score = ev.overallScore;
          }
          if (typeof ev.updatedAt === 'number') nextJob.updated = ev.updatedAt;
          if (kind === 'suite_done' && ev.packId && typeof ev.score === 'number') {
            nextJob.packScores = { ...(nextJob.packScores || {}), [ev.packId]: ev.score };
          }
          return nextJob;
        });

        if (foundJob || nextActiveId !== nextState.activeId) {
          nextState = {
            ...nextState,
            activeId: nextActiveId,
            jobs: foundJob ? nextJobs : nextState.jobs,
          };
        }
      }
      return nextState;
    });

    // 3. Apply EVERY event in FIFO order to `detailsMap[runId]` (zero dropped case_done / suite_done!)
    setDetailsMap((initial) => {
      let nextMap = initial;
      for (const ev of batch) {
        const runId = ev.runId;
        const existing = nextMap[runId];
        const summaryFallback = stateRef.current?.jobs?.find((j) => j.id === runId);
        if (!existing && !summaryFallback && ev.event !== 'case_done' && ev.event !== 'suite_done') {
          continue;
        }
        const nextDetail = applyBenchEventToDetail(existing, summaryFallback, ev, curPacks);
        if (nextMap === initial) nextMap = { ...initial };
        nextMap[runId] = nextDetail;
      }
      return nextMap;
    });

    // 4. Clean reconciliation fetch on run_started / suite_done / run_done (or missed-frame self-heal)
    const fullRefreshRuns = new Set<string>();
    for (const ev of batch) {
      if (ev.event === 'run_started' || ev.event === 'suite_done' || ev.event === 'run_done') {
        fullRefreshRuns.add(ev.runId);
      }
    }
    if (!authExpiredRef.current) {
      if (fullRefreshRuns.size > 0) {
        void loadStateRef.current();
        for (const rid of fullRefreshRuns) {
          void loadDetailRef.current(rid);
        }
      } else {
        const simDetails: Record<string, BenchLocalJobDetail> = { ...detailsMapRef.current };
        const reconcileIds = new Set<string>();
        for (const ev of batch) {
          const runId = ev.runId;
          const existing = simDetails[runId];
          const summaryFallback = stateRef.current?.jobs?.find((j) => j.id === runId);
          if (!existing && !summaryFallback && ev.event !== 'case_done') continue;
          const nextDetail = applyBenchEventToDetail(existing, summaryFallback, ev, curPacks);
          simDetails[runId] = nextDetail;
          if (typeof ev.done === 'number' && ev.done > 0) {
            const localCompleted = extractSuites(nextDetail).reduce((acc, s) => {
              const doneInSuite = s.results.filter((r) => {
                const raw = (r.status || '').toLowerCase();
                const k = normalizeStatusKey(raw);
                return k !== 'missing' && k !== 'running' && raw !== 'cancelled';
              }).length;
              return acc + doneInSuite;
            }, 0);
            if (ev.done > localCompleted) {
              reconcileIds.add(runId);
            }
          }
        }
        for (const rid of reconcileIds) {
          scheduleReconcileDetail(rid);
        }
      }
    }
  }, [scheduleReconcileDetail]);

  const enqueueBenchEvent = useCallback(
    (ev: BenchLocalLiveEvent) => {
      if (!ev || !ev.runId) return;
      pendingBenchEventsRef.current.push(ev);
      if (!flushScheduledRef.current) {
        flushScheduledRef.current = true;
        queueMicrotask(flushPendingBenchEvents);
      }
    },
    [flushPendingBenchEvents],
  );

  // Lossless BenchLocal SSE subscription (direct synchronous AppContext callback, or fallback EventSource)
  useEffect(() => {
    if (!isAdmin || authExpired) return;
    if (subscribeBenchLocalEvents) {
      return subscribeBenchLocalEvents(enqueueBenchEvent);
    }
    const es = new EventSource('/console-api/stream', { withCredentials: true });
    const onBenchEvent = (ev: Event) => {
      try {
        const parsed = JSON.parse((ev as MessageEvent<string>).data) as BenchLocalLiveEvent;
        if (parsed && typeof parsed.runId === 'string') {
          enqueueBenchEvent(parsed);
        }
      } catch {
        // ignore malformed payload
      }
    };
    es.addEventListener('benchlocal_event', onBenchEvent);
    return () => {
      es.removeEventListener('benchlocal_event', onBenchEvent);
      es.close();
    };
  }, [subscribeBenchLocalEvents, enqueueBenchEvent, isAdmin, authExpired]);

  useEffect(() => {
    return () => {
      if (reconcileTimerRef.current !== null) {
        window.clearTimeout(reconcileTimerRef.current);
        reconcileTimerRef.current = null;
      }
    };
  }, []);

  // Persist lightweight view selection
  useEffect(() => {
    if (!selectionInit) return;
    try {
      localStorage.setItem(PREFS_KEY, JSON.stringify({ selected: selectedPacks, name: runName }));
    } catch {
      // ignore
    }
  }, [selectionInit, selectedPacks, runName]);

  useEffect(() => {
    try {
      localStorage.setItem(VIEW_KEY, JSON.stringify({ currentId, compareOneId, compareTwoId }));
    } catch {
      // ignore
    }
  }, [currentId, compareOneId, compareTwoId]);

  const activeRunId = useMemo(
    () =>
      state?.activeId ||
      state?.jobs?.find((j) => !isTerminal(j.state))?.id ||
      null,
    [state?.activeId, state?.jobs],
  );
  const activeRunning = Boolean(activeRunId);

  // Gentle 15-second fallback reconciliation poll ONLY when active run is in progress AND !sseConnected
  useEffect(() => {
    if (!activeRunning || sseConnected || authExpired) return;
    const targetId = activeRunId || currentId;
    const t = window.setInterval(() => {
      void loadState();
      if (targetId) void loadDetail(targetId);
    }, FALLBACK_RECONCILE_POLL_MS);
    return () => window.clearInterval(t);
  }, [activeRunning, activeRunId, sseConnected, authExpired, currentId, loadState, loadDetail]);

  // Zero-network local 1s elapsed timer ONLY while a question is actively streaming
  const hasLiveScenario = Boolean(activeRunning && !authExpired && liveProgress?.scenarioId);
  useEffect(() => {
    if (!hasLiveScenario) return;
    const timer = window.setInterval(() => {
      setLiveClockNow(Date.now());
    }, 1000);
    return () => window.clearInterval(timer);
  }, [hasLiveScenario]);

  // Helpers for pack selection counts
  const defaultIds = useMemo(() => defaultPackIds(packs), [packs]);
  const defaultCaseCount = useMemo(
    () => packs.filter((p) => defaultIds.includes(p.id)).reduce((a, p) => a + packCountOf(p), 0),
    [packs, defaultIds],
  );
  const totalCaseCount = useMemo(() => packs.reduce((a, p) => a + packCountOf(p), 0), [packs]);
  const selectedCaseCount = useMemo(
    () => packs.filter((p) => selectedPacks.includes(p.id)).reduce((a, p) => a + packCountOf(p), 0),
    [packs, selectedPacks],
  );
  const selectedUnavailable = useMemo(
    () => selectedPacks.some((id) => state?.readiness?.[id] && !state.readiness[id].ready),
    [selectedPacks, state?.readiness],
  );

  const togglePack = (id: string) => {
    setSelectedPacks((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const applyDefaultMaxThinking = useCallback(() => {
    if (capabilities?.toggle !== false && maxSupportedEffort !== 'default') {
      setThinkingMode('on');
      setThinkingEffort(maxSupportedEffort);
    } else {
      setThinkingMode('default');
      setThinkingEffort('default');
    }
  }, [capabilities?.toggle, maxSupportedEffort]);

  const applyFormFromOptions = (rawOpts?: Record<string, unknown>) => {
    const opt = rawOpts || {};
    const src = asRec(opt.sampling) || asRec(opt.generation) || opt;
    const next: SamplingForm = { ...EMPTY_SAMPLING_FORM };
    for (const key of SAMPLING_KEYS) {
      const v = opt[key] ?? src[key];
      if (typeof v === 'number' && Number.isFinite(v)) next[key] = String(v);
    }
    setSamplingForm(next);
    thinkingTouchedRef.current = true;
    const th = opt.thinking;
    if (th === 'off' || th === false) setThinkingMode('off');
    else if (th === 'on' || th === true) setThinkingMode('on');
    else setThinkingMode('default');

    const eff = opt.effort;
    if (eff === 'custom' || eff === 'budget') {
      setThinkingEffort(canCustomBudget ? 'custom' : maxSupportedEffort);
    } else if (
      eff === 'low' ||
      eff === 'medium' ||
      eff === 'high' ||
      eff === 'xhigh'
    ) {
      setThinkingEffort(supportedEfforts.includes(eff) ? eff : maxSupportedEffort);
    } else {
      setThinkingEffort('default');
    }
    setSamplingSource(opt.samplingSource === 'pack' ? 'pack' : 'auto');
  };

  const handlePresetChange = (key: string) => {
    setSelectedPresetKey(key);
    if (key === 'default') {
      setSamplingForm(EMPTY_SAMPLING_FORM);
      thinkingTouchedRef.current = false;
      applyDefaultMaxThinking();
      setSamplingSource('auto');
      setPresetNameInput('');
      return;
    }
    if (key === 'custom') return;
    if (key.startsWith('builtin:')) {
      const idx = Number(key.slice('builtin:'.length));
      const p = builtinPresets[idx];
      if (p) {
        applyFormFromOptions((p.options || p.sampling || {}) as unknown as Record<string, unknown>);
        setPresetNameInput(p.name || '');
      }
      return;
    }
    if (key.startsWith('saved:')) {
      const name = key.slice('saved:'.length);
      const p = customPresets.find((x) => x.name === name);
      if (p) {
        applyFormFromOptions({ samplingSource: 'pack', ...(p.options || p.sampling || {}) } as unknown as Record<string, unknown>);
        setPresetNameInput(p.name);
      }
    }
  };

  const buildValidatedOptions = (): {
    options: BenchLocalSampling & Record<string, unknown>;
    sampling: BenchLocalSampling;
  } => {
    const useCard = Boolean(modelCard) && samplingSource !== 'pack';
    const baseLabel = useCard ? '模型卡推荐' : '题包默认';
    const effectiveEffort: BenchLocalEffortValue =
      thinkingMode === 'on' ? thinkingEffort : 'default';
    const wireEffort = effectiveEffort as BenchLocalEffort;
    const options: BenchLocalSampling & Record<string, unknown> = {
      samplingSource,
      thinking: thinkingMode,
      effort: wireEffort,
      presetName:
        presetNameInput.trim() ||
        (selectedPresetKey === 'default'
          ? baseLabel
          : selectedPresetKey.startsWith('saved:')
            ? selectedPresetKey.slice('saved:'.length)
            : '自定义'),
    };
    const sampling: BenchLocalSampling = {
      samplingSource,
      thinking: thinkingMode,
      effort: wireEffort,
    };

    for (const key of SAMPLING_KEYS) {
      const raw = samplingForm[key].trim();
      if (raw === '') continue;
      const n = Number(raw);
      if (!Number.isFinite(n)) {
        const keyLabel = SAMPLING_META.find((m) => m.key === key)?.label || key;
        throw new Error(`参数「${keyLabel}」必须是有效数字`);
      }
      options[key] = n;
      (sampling as unknown as Record<string, unknown>)[key] = n;
    }

    if (thinkingMode === 'on' && effectiveEffort === 'custom') {
      if (!capabilities?.budget) {
        throw new Error('当前模型不支持自定义思考预算 Token');
      }
      if (!options.thinking_token_budget) {
        throw new Error('自定义思考预算需在高级采样参数中填写「思考预算 Token」');
      }
    } else if (thinkingMode === 'on' && effectiveEffort !== 'default' && capabilities?.budget) {
      const resolvedBudgets: Record<string, number> = { ...BUDGET_PRESETS };
      const capBudgets = asRec(capabilities.budgets);
      const stateBudgets = asRec(state?.thinkingBudgets);
      const archKey = state?.currentModel?.arch || '';
      const archBudgets =
        (archKey && stateBudgets ? asRec(stateBudgets[archKey]) : null) ||
        (stateBudgets ? asRec(stateBudgets.default) : null);
      for (const srcMap of [archBudgets, capBudgets]) {
        if (!srcMap) continue;
        for (const [k, v] of Object.entries(srcMap)) {
          if (typeof v === 'number' && Number.isFinite(v) && v > 0) {
            resolvedBudgets[k] = v;
          }
        }
      }
      if (resolvedBudgets[effectiveEffort]) {
        options.thinking_token_budget = resolvedBudgets[effectiveEffort];
        sampling.thinking_token_budget = resolvedBudgets[effectiveEffort];
      }
    }

    if (options.top_k === 0) {
      throw new Error('候选词数 (Top-K) 请填写 -1 或正整数');
    }
    const reqTimeout = asNum(options.request_timeout_seconds);
    if (reqTimeout !== null && (reqTimeout < 1 || reqTimeout > MAX_REQUEST_TIMEOUT)) {
      throw new Error(`单题超时 (秒) 需在 1 ~ ${MAX_REQUEST_TIMEOUT} 之间`);
    }
    const bgt = asNum(options.thinking_token_budget);
    const maxTok = asNum(options.max_tokens);
    if (bgt !== null && maxTok !== null && maxTok <= bgt) {
      throw new Error('最大生成 Token 必须大于思考预算 Token');
    }
    return { options, sampling };
  };

  const handleSavePreset = async () => {
    const clean = presetNameInput.trim();
    if (!clean) {
      toast('请输入要保存的参数方案名称', 'warn');
      return;
    }
    setBusyPreset(true);
    try {
      const { options, sampling } = buildValidatedOptions();
      const presetOptions: BenchLocalSampling & Record<string, unknown> = {
        ...sampling,
        ...options,
        presetName: clean,
      };
      const next = await api.saveBenchLocalPreset({
        name: clean,
        options: presetOptions,
      });
      setState(next);
      setSelectedPresetKey(`saved:${clean}`);
      toast(`已保存参数方案：${clean}`, 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '保存参数方案失败', 'error');
    } finally {
      setBusyPreset(false);
    }
  };

  const handleDeletePreset = async () => {
    if (!selectedPresetKey.startsWith('saved:')) return;
    const name = selectedPresetKey.slice('saved:'.length);
    setBusyPreset(true);
    try {
      const next = await api.deleteBenchLocalPreset(name);
      setState(next);
      setSelectedPresetKey('default');
      setPresetNameInput('');
      toast(`已删除参数方案：${name}`, 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '删除参数方案失败', 'error');
    } finally {
      setBusyPreset(false);
    }
  };

  const handleToggleEnabled = async () => {
    if (!state) return;
    try {
      const next = await api.updateBenchLocal({ enabled: !state.enabled });
      setState(next);
      toast(`BenchLocal 已${next.enabled ? '启用' : '停用'}`, 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '更新开关失败', 'error');
    }
  };

  const handleStart = async () => {
    if (selectedPacks.length === 0) {
      toast('请至少选择一个评测题包', 'warn');
      return;
    }
    let options: BenchLocalSampling & Record<string, unknown>;
    let sampling: BenchLocalSampling;
    try {
      const built = buildValidatedOptions();
      options = built.options;
      sampling = built.sampling;
    } catch (err) {
      toast(err instanceof Error ? err.message : '参数无效', 'error');
      return;
    }
    const effectiveEffort: BenchLocalEffort = (
      thinkingMode === 'on' ? thinkingEffort : 'default'
    ) as BenchLocalEffort;
    const timeoutVal = asNum(options.request_timeout_seconds);
    const budgetVal = asNum(options.thinking_token_budget);
    setBusyStart(true);
    try {
      const res = await api.startBenchLocal({
        name: runName.trim().slice(0, 100),
        packIds: selectedPacks,
        samplingSource,
        ...(timeoutVal !== null ? { request_timeout_seconds: timeoutVal } : {}),
        effort: effectiveEffort,
        ...(budgetVal !== null ? { thinking_token_budget: budgetVal } : {}),
        thinking: thinkingMode === 'default' ? 'default' : thinkingMode,
        sampling,
        options,
      });
      toast('已启动 BenchLocal 能力评测', 'ok');
      setCurrentId(res.id);
      setPacksExpanded(false);
      void loadState();
    } catch (err) {
      if (isUnauthorizedError(err)) {
        setAuthExpired(true);
        return;
      }
      toast(err instanceof Error ? err.message : '启动评测失败', 'error');
    } finally {
      setBusyStart(false);
    }
  };

  const handleStop = async () => {
    const id = state?.activeId || currentId;
    if (!id) return;
    try {
      await api.cancelBenchLocal(id);
      toast('已发送停止指令', 'info');
      void loadState();
    } catch (err) {
      if (isUnauthorizedError(err)) {
        setAuthExpired(true);
        return;
      }
      toast(err instanceof Error ? err.message : '停止评测失败', 'error');
    }
  };

  const handleResume = async () => {
    if (!currentRecord || activeRunning) return;
    const targetId = currentRecord.id;
    setBusyResume(true);
    try {
      const res = await postResumeBenchLocal(targetId);
      const resumedId = res.id || targetId;
      toast('已原地恢复评测（跳过已完成题目）', 'ok');
      setCurrentId(resumedId);
      setPacksExpanded(false);
      const now = Date.now();
      setLiveClockNow(now);
      setLiveProgress({
        runId: resumedId,
        packId: null,
        scenarioId: null,
        liveTokens: null,
        baseElapsedMs: null,
        anchorLocalMs: now,
        ttftMs: null,
        attempts: null,
      });
      setState((prev) => {
        if (!prev) return prev;
        return {
          ...prev,
          activeId: resumedId,
          jobs: (prev.jobs || []).map((j) =>
            j.id === resumedId ? { ...j, state: res.state || 'running' } : j,
          ),
        };
      });
      setDetailsMap((prev) => {
        const existing = prev[resumedId];
        if (!existing) return prev;
        return {
          ...prev,
          [resumedId]: {
            ...existing,
            state: res.state || 'running',
            error: null,
          },
        };
      });
    } catch (err) {
      if (isUnauthorizedError(err)) {
        setAuthExpired(true);
        return;
      }
      toast(err instanceof Error ? err.message : '断点续跑启动失败', 'error');
    } finally {
      setBusyResume(false);
    }
  };

  const handleManualRefresh = () => {
    attemptedCompareIdsRef.current.clear();
    void loadState();
    if (currentId) void loadDetail(currentId);
    if (compareOneId && !detailsMap[compareOneId]) {
      attemptedCompareIdsRef.current.add(compareOneId);
      void loadDetail(compareOneId);
    }
    if (compareTwoId && !detailsMap[compareTwoId]) {
      attemptedCompareIdsRef.current.add(compareTwoId);
      void loadDetail(compareTwoId);
    }
  };

  const handleRelogin = async () => {
    setReloginBusy(true);
    try {
      let me: Awaited<ReturnType<typeof api.authMe>>;
      try {
        me = await api.authMe();
      } catch (authErr) {
        if (isUnauthorizedError(authErr)) {
          attemptedCompareIdsRef.current.clear();
          await refreshAuth();
          return;
        }
        toast('网络连接暂时不可用，请稍后重试', 'warn');
        return;
      }

      if (me.authenticated === false) {
        attemptedCompareIdsRef.current.clear();
        await refreshAuth();
        return;
      }

      attemptedCompareIdsRef.current.clear();
      try {
        const fresh = await api.getBenchLocal();
        setAuthExpired(false);
        applyLoadedState(fresh);
        await refreshAuth();
        if (currentId) await loadDetail(currentId);
        toast('会话已恢复，已同步最新评测进度', 'ok');
      } catch (probeErr) {
        if (isUnauthorizedError(probeErr)) {
          await refreshAuth();
          return;
        }
        setAuthExpired(false);
        await refreshAuth();
        toast(
          probeErr instanceof Error ? probeErr.message : '同步评测状态失败，请稍后刷新重试',
          'warn',
        );
      }
    } finally {
      setReloginBusy(false);
    }
  };

  const handleReplay = async () => {
    if (!currentId) return;
    setBusyStart(true);
    try {
      const res = await api.startBenchLocal({
        name: (runName.trim() || `${reportLabel(currentRecord)} (复测)`).slice(0, 100),
        packIds: currentRecord?.selection || selectedPacks,
        replayId: currentId,
      });
      toast('已按同方案发起复测', 'ok');
      setCurrentId(res.id);
      setPacksExpanded(false);
      void loadState();
    } catch (err) {
      if (isUnauthorizedError(err)) {
        setAuthExpired(true);
        return;
      }
      toast(err instanceof Error ? err.message : '复测启动失败', 'error');
    } finally {
      setBusyStart(false);
    }
  };

  const handleRepair = async () => {
    if (!repairPlan) return;
    setBusyStart(true);
    try {
      const res = await api.startBenchLocal({
        name: `${reportLabel(currentRecord)} (补跑 ${repairPlan.count} 题)`.slice(0, 100),
        packIds: repairPlan.packIds,
        scenarioSelection: repairPlan.scenarioSelection,
        options: repairPlan.options,
      });
      toast(`已发起补跑缺失与错误（${repairPlan.count} 题）`, 'ok');
      setCurrentId(res.id);
      setPacksExpanded(false);
      void loadState();
    } catch (err) {
      if (isUnauthorizedError(err)) {
        setAuthExpired(true);
        return;
      }
      toast(err instanceof Error ? err.message : '补跑启动失败', 'error');
    } finally {
      setBusyStart(false);
    }
  };

  const handleRerunCase = async (packId: string, scenarioId: string) => {
    setBusyStart(true);
    try {
      let options: BenchLocalSampling & Record<string, unknown> = {};
      try {
        options = buildValidatedOptions().options;
      } catch {
        // fallback to defaults
      }
      const res = await api.startBenchLocal({
        name: `重跑单题 ${scenarioId}`,
        packIds: [packId],
        scenarioSelection: { [packId]: [scenarioId] },
        options,
      });
      toast(`已发起重跑单题：${scenarioId}`, 'ok');
      setDrawerCase(null);
      setCurrentId(res.id);
      void loadState();
    } catch (err) {
      if (isUnauthorizedError(err)) {
        setAuthExpired(true);
        return;
      }
      toast(err instanceof Error ? err.message : '重跑单题失败', 'error');
    } finally {
      setBusyStart(false);
    }
  };

  const handleRenameSubmit = async () => {
    if (!currentId || !renameText.trim()) return;
    try {
      await api.renameBenchLocal(currentId, renameText.trim());
      setRenaming(false);
      toast('已保存评测名称', 'ok');
      void loadState();
      void loadDetail(currentId);
    } catch (err) {
      if (isUnauthorizedError(err)) {
        setAuthExpired(true);
        return;
      }
      toast(err instanceof Error ? err.message : '重命名失败', 'error');
    }
  };

  const handleDeleteConfirm = async () => {
    if (!currentId) return;
    setDeleteBusy(true);
    try {
      await api.deleteBenchLocal(currentId);
      setCompareOneId((prev) => (prev === currentId ? '' : prev));
      setCompareTwoId((prev) => (prev === currentId ? '' : prev));
      setCurrentId('');
      setDeleteOpen(false);
      toast('已删除评测记录', 'ok');
      void loadState();
    } catch (err) {
      if (isUnauthorizedError(err)) {
        setAuthExpired(true);
        return;
      }
      toast(err instanceof Error ? err.message : '删除失败', 'error');
    } finally {
      setDeleteBusy(false);
    }
  };

  const handleExport = async () => {
    if (!currentId) return;
    const fmt: BenchLocalExportFormat = exportFormat === 'csv' ? 'csv' : 'json';
    const detailed = exportFormat === 'detailed';
    try {
      const url = api.benchLocalExportUrl(currentId, fmt, detailed);
      const resp = await fetch(url, { credentials: 'same-origin' });
      if (resp.status === 401) {
        setAuthExpired(true);
        return;
      }
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const ctype = resp.headers.get('content-type') || '';
      const raw = await resp.text();
      let filename = `benchlocal-${currentId.slice(0, 8)}${detailed ? '-detailed' : ''}.${fmt}`;
      let body = raw;
      if (ctype.includes('application/json')) {
        try {
          const parsed = JSON.parse(raw) as { filename?: string; content?: unknown };
          if (parsed && 'content' in parsed) {
            filename = parsed.filename || filename;
            body = typeof parsed.content === 'string' ? parsed.content : JSON.stringify(parsed.content, null, 2);
          }
        } catch {
          // keep raw JSON
        }
      }
      downloadBlob(
        body,
        filename,
        fmt === 'csv' ? 'text/csv;charset=utf-8' : 'application/json;charset=utf-8',
      );
      toast('报告已导出', 'ok');
    } catch (err) {
      toast(err instanceof Error ? err.message : '导出报告失败', 'error');
    }
  };

  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    if (file.size > 24 * 1024 * 1024) {
      toast('导入报告不能超过 24 MiB', 'warn');
      return;
    }
    try {
      const parsed = JSON.parse(await file.text()) as unknown;
      const res = await api.importBenchLocal({
        report: parsed,
        name: file.name.replace(/\.json$/i, ''),
      });
      toast('报告已导入；当前运行模型未改变', 'ok');
      if (!currentId) setCurrentId(res.id);
      else if (res.id !== currentId) setCompareOneId(res.id);
      void loadState();
    } catch (err) {
      toast(err instanceof Error ? err.message : '导入报告失败（请确认 JSON 格式有效）', 'error');
    }
  };

  const jobs = state?.jobs || [];
  const currentJobSummary = jobs.find((j) => j.id === currentId) || null;
  const currentRecord: BenchLocalJobDetail | BenchLocalJobSummary | null =
    (currentId ? detailsMap[currentId] : null) || currentJobSummary;
  const compareOneRecord = compareOneId
    ? detailsMap[compareOneId] || jobs.find((j) => j.id === compareOneId) || null
    : null;
  const compareTwoRecord = compareTwoId
    ? detailsMap[compareTwoId] || jobs.find((j) => j.id === compareTwoId) || null
    : null;

  const comparedRuns = useMemo(() => {
    const seen = new Set<string>();
    const list: Array<BenchLocalJobSummary | BenchLocalJobDetail> = [];
    for (const r of [currentRecord, compareOneRecord, compareTwoRecord]) {
      if (r && !seen.has(r.id)) {
        seen.add(r.id);
        list.push(r);
      }
    }
    return list;
  }, [currentRecord, compareOneRecord, compareTwoRecord]);

  const compWarning = useMemo(() => comparabilityNotes(comparedRuns), [comparedRuns]);

  const overviewPacks = useMemo(() => {
    const sel = currentRecord?.selection;
    if (Array.isArray(sel) && sel.length > 0) {
      const matched = packs.filter((p) => sel.includes(p.id));
      if (matched.length > 0) return matched;
    }
    if (selectedPacks.length > 0) {
      const matched = packs.filter((p) => selectedPacks.includes(p.id));
      if (matched.length > 0) return matched;
    }
    return packs;
  }, [packs, currentRecord?.selection, selectedPacks]);

  const radarAxes = useMemo(
    () => overviewPacks.map((p) => ({ id: p.id, label: packLabelOf(p) })),
    [overviewPacks],
  );

  const radarRuns = useMemo(
    () =>
      comparedRuns.map((run, idx) => {
        const scores: Record<string, number | null> = {};
        for (const p of overviewPacks) scores[p.id] = packScoreInJob(run, p.id);
        return {
          id: run.id,
          label: reportLabel(run),
          color: COMPARE_COLORS[idx % COMPARE_COLORS.length],
          dash: COMPARE_DASH[idx],
          scores,
        };
      }),
    [comparedRuns, overviewPacks],
  );

  const currentSuites = useMemo(() => extractSuites(currentRecord), [currentRecord]);
  const resumeInfo = useMemo(
    () => computeResumeInfo(currentRecord, currentSuites, packs),
    [currentRecord, currentSuites, packs],
  );
  const canShowResume = Boolean(resumeInfo) && !activeRunning;
  const resumeDisabledReason = !state?.enabled
    ? '请先启用 BenchLocal'
    : !state?.currentModel?.running
      ? '请先启动模型'
      : undefined;
  const resumeDisabled = Boolean(resumeDisabledReason);

  const repairPlan = useMemo(
    () => buildRepairPlan(currentRecord as BenchLocalJobDetail | null, packs),
    [currentRecord, packs],
  );
  const repairDisabled =
    !repairPlan ||
    activeRunning ||
    !state?.currentModel?.running ||
    Boolean(
      currentRecord?.model?.name &&
        state?.currentModel?.modelName &&
        state.currentModel.modelName !== currentRecord.model.name,
    );

  // Active job progress + live streaming token counter
  const activeIsRunning = Boolean(currentRecord && !isTerminal(currentRecord.state));
  const progDone = currentRecord?.done ?? 0;
  const progTotal = currentRecord?.total ?? 0;
  const progPct = progTotal > 0 ? Math.min(100, Math.round((progDone / progTotal) * 100)) : 6;

  const liveForCurrentRun = useMemo(() => {
    if (!currentRecord || !activeIsRunning) return null;
    if (liveProgress && liveProgress.runId === currentRecord.id) {
      const elapsed =
        liveProgress.baseElapsedMs !== null
          ? authExpired
            ? liveProgress.baseElapsedMs
            : liveProgress.baseElapsedMs + Math.max(0, liveClockNow - liveProgress.anchorLocalMs)
          : null;
      return {
        packId: liveProgress.packId,
        scenarioId: liveProgress.scenarioId,
        liveTokens: liveProgress.liveTokens,
        elapsedMs: elapsed,
        ttftMs: liveProgress.ttftMs,
        attempts: liveProgress.attempts,
      };
    }
    const activeSuite = currentSuites.find((s) => Boolean(s.current));
    if (activeSuite) {
      return {
        packId: activeSuite.id,
        scenarioId: activeSuite.current || null,
        liveTokens: null,
        elapsedMs: null,
        ttftMs: null,
        attempts: null,
      };
    }
    const curRec = asRec((currentRecord as unknown as Record<string, unknown>).current);
    if (curRec) {
      return {
        packId: asStr(curRec.packId) || asStr(curRec.suiteId),
        scenarioId: asStr(curRec.scenarioId) || asStr(curRec.id),
        liveTokens: asNum(curRec.liveTokens),
        elapsedMs: asNum(curRec.elapsedMs),
        ttftMs: asNum(curRec.ttftMs),
        attempts: asNum(curRec.attempts),
      };
    }
    return null;
  }, [currentRecord, activeIsRunning, liveProgress, liveClockNow, authExpired, currentSuites]);

  // Effort-aware timeout default (`300s` off/low/medium, `600s` high, `900s` xhigh, configurable up to `3600s`)
  const autoTimeoutSeconds = useMemo(
    () =>
      resolveAutoRequestTimeoutSeconds(
        thinkingMode,
        thinkingEffort,
        samplingForm.thinking_token_budget,
      ),
    [thinkingMode, thinkingEffort, samplingForm.thinking_token_budget],
  );
  const manualTimeoutSeconds = useMemo(() => {
    const raw = samplingForm.request_timeout_seconds.trim();
    if (!raw) return null;
    const n = Number(raw);
    return Number.isFinite(n) && n > 0 ? n : null;
  }, [samplingForm.request_timeout_seconds]);
  const effectiveTimeoutSeconds = manualTimeoutSeconds ?? autoTimeoutSeconds;

  // Placeholder helper honoring model card & effort-aware request_timeout_seconds
  const getPlaceholder = (key: SamplingKey, fallback?: string): string => {
    if (key === 'request_timeout_seconds') {
      return `自动 ${autoTimeoutSeconds}s (上限 ${MAX_REQUEST_TIMEOUT}s)`;
    }
    if (key === 'seed') return '随机';
    if (modelCard && samplingSource !== 'pack') {
      const cardBranch = asRec(modelCard[thinkingMode === 'off' ? 'nonThinking' : 'thinking']);
      if (cardBranch && cardBranch[key] !== undefined && cardBranch[key] !== null) {
        return `模型卡 ${String(cardBranch[key])}`;
      }
    }
    return fallback || '跟随模型卡/题包';
  };

  // On-demand lazy case trace loader (`GET /console-api/benchlocal/case`) with bounded 16-entry LRU cache
  const activeDetailRunId = currentRecord?.id || currentId;
  const drawerBaseResult = useMemo(() => {
    if (!drawerCase) return null;
    const suite = currentSuites.find((s) => s.id === drawerCase.packId);
    return suite?.results.find((r) => r.scenarioId === drawerCase.scenarioId) || null;
  }, [drawerCase, currentSuites]);
  const drawerBaseStatus = drawerBaseResult?.status || '';
  const drawerHasInlineTrace = hasInlineCaseTrace(drawerBaseResult);
  const activeCaseCacheKey =
    activeDetailRunId && drawerCase
      ? `${activeDetailRunId}::${drawerCase.packId}::${drawerCase.scenarioId}`
      : '';

  useEffect(() => {
    if (!drawerCase || !activeDetailRunId || !activeCaseCacheKey) {
      setCaseTraceView((prev) =>
        prev.key === '' && !prev.loading && !prev.error && !prev.data
          ? prev
          : { key: '', loading: false, error: null, data: null },
      );
      return;
    }

    if (drawerHasInlineTrace) {
      setCaseTraceView({ key: activeCaseCacheKey, loading: false, error: null, data: null });
      return;
    }

    const normStatus = normalizeStatusKey(drawerBaseStatus);
    const isCurrentlyRunning =
      normStatus === 'running' ||
      (liveForCurrentRun?.packId === drawerCase.packId &&
        liveForCurrentRun?.scenarioId === drawerCase.scenarioId);
    if (!drawerBaseResult || normStatus === 'missing' || isCurrentlyRunning) {
      setCaseTraceView({ key: activeCaseCacheKey, loading: false, error: null, data: null });
      return;
    }

    const cache = caseTraceCacheRef.current;
    const cached = cache.get(activeCaseCacheKey);
    if (cached && caseTraceReloadSeq === 0) {
      cache.delete(activeCaseCacheKey);
      cache.set(activeCaseCacheKey, cached);
      setCaseTraceView({ key: activeCaseCacheKey, loading: false, error: null, data: cached });
      return;
    }

    if (authExpired) {
      setCaseTraceView({
        key: activeCaseCacheKey,
        loading: false,
        error: '登录会话已过期，请重新登录后查看单题完整轨迹',
        data: cached || null,
      });
      return;
    }

    let cancelled = false;
    setCaseTraceView({
      key: activeCaseCacheKey,
      loading: true,
      error: null,
      data: cached || null,
    });

    void fetchBenchCaseDetail(activeDetailRunId, drawerCase.packId, drawerCase.scenarioId)
      .then((raw) => {
        const normalized = normalizeCaseTracePayload(raw);
        cache.delete(activeCaseCacheKey);
        cache.set(activeCaseCacheKey, normalized);
        while (cache.size > CASE_TRACE_CACHE_MAX) {
          const oldestKey = cache.keys().next().value;
          if (oldestKey !== undefined) cache.delete(oldestKey);
          else break;
        }
        if (!cancelled) {
          setCaseTraceView({
            key: activeCaseCacheKey,
            loading: false,
            error: null,
            data: normalized,
          });
        }
      })
      .catch((err) => {
        if (cancelled) return;
        if (isUnauthorizedError(err)) {
          setAuthExpired(true);
          setCaseTraceView({
            key: activeCaseCacheKey,
            loading: false,
            error: '登录会话已过期，请重新登录后查看单题完整轨迹',
            data: null,
          });
          return;
        }
        setCaseTraceView({
          key: activeCaseCacheKey,
          loading: false,
          error: err instanceof Error ? err.message : '加载单题轨迹详情失败',
          data: null,
        });
      });

    return () => {
      cancelled = true;
    };
  }, [
    drawerCase,
    activeDetailRunId,
    activeCaseCacheKey,
    drawerBaseResult,
    drawerBaseStatus,
    drawerHasInlineTrace,
    liveForCurrentRun?.packId,
    liveForCurrentRun?.scenarioId,
    authExpired,
    caseTraceReloadSeq,
  ]);

  // Cross-lookup scenario metadata + merged lazy trace for slide-over drawer
  const drawerInfo = useMemo(() => {
    if (!drawerCase) return null;
    const pack = packs.find((p) => p.id === drawerCase.packId);
    const suite = currentSuites.find((s) => s.id === drawerCase.packId);
    const meta =
      (suite?.scenarios || []).find((s) => s.id === drawerCase.scenarioId) ||
      (pack?.scenarios || []).find((s) => s.id === drawerCase.scenarioId) ||
      null;
    const baseResult = suite?.results.find((r) => r.scenarioId === drawerCase.scenarioId) || null;
    const tracePatch =
      (activeCaseCacheKey && caseTraceView.key === activeCaseCacheKey
        ? caseTraceView.data
        : null) ||
      (activeCaseCacheKey ? caseTraceCacheRef.current.get(activeCaseCacheKey) || null : null);
    const result: ExtendedScenarioResult | null = baseResult
      ? tracePatch
        ? { ...baseResult, ...tracePatch }
        : baseResult
      : tracePatch
        ? ({
            scenarioId: drawerCase.scenarioId,
            packId: drawerCase.packId,
            status: tracePatch.status || 'missing',
            ...tracePatch,
          } as ExtendedScenarioResult)
        : null;
    const detailCards: BenchLocalDetailCard[] = Array.isArray(meta?.detailCards) ? meta!.detailCards! : [];
    const traceLoading = Boolean(activeCaseCacheKey && caseTraceView.key === activeCaseCacheKey && caseTraceView.loading);
    const traceError = activeCaseCacheKey && caseTraceView.key === activeCaseCacheKey ? caseTraceView.error : null;
    return { pack, suite, meta, result, detailCards, traceLoading, traceError };
  }, [drawerCase, packs, currentSuites, activeCaseCacheKey, caseTraceView]);

  return (
    <div className="bl-flow" data-testid="benchlocal-panel" style={{ display: 'flex', flexDirection: 'column', gap: 14, padding: '14px 18px 28px' }}>
      {/* Row 1 — Compact Action & Control Strip */}
      <div
        className="chart-card"
        style={{
          display: 'flex',
          flexDirection: 'row',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 10,
          padding: '10px 14px',
        }}
      >
        <div className="bl-toolbar-main">
          <input
            className="input"
            style={{ width: 176, height: 32 }}
            placeholder="测试名称（可选）"
            value={runName}
            onChange={(e) => setRunName(e.target.value)}
          />

          {state?.activeId ? (
            <button type="button" className="btn btn-danger" style={{ height: 32 }} onClick={() => void handleStop()}>
              <Square size={12} />
              停止评测
            </button>
          ) : (
            <button
              type="button"
              className="btn btn-primary"
              style={{ height: 32 }}
              disabled={
                busyStart ||
                !state?.enabled ||
                selectedPacks.length === 0 ||
                !state?.currentModel?.running ||
                selectedUnavailable
              }
              title={
                !state?.currentModel?.running
                  ? '请先启动模型'
                  : selectedUnavailable
                    ? '所选题包中有未就绪项'
                    : undefined
              }
              onClick={() => void handleStart()}
            >
              <Play size={12} />
              开始评测 (已选 {selectedPacks.length} 类 · {selectedCaseCount} 题)
            </button>
          )}

          <select
            className="select"
            data-testid="bl-thinking-select"
            aria-label="思考档位"
            style={{ height: 32 }}
            value={unifiedThinkingValue}
            onChange={(e) => {
              const v = e.target.value;
              thinkingTouchedRef.current = true;
              if (v === 'off') {
                setThinkingMode('off');
                setThinkingEffort('default');
              } else if (v === 'default') {
                setThinkingMode('default');
                setThinkingEffort('default');
              } else if (v === 'custom') {
                setThinkingMode('on');
                setThinkingEffort('custom');
                setAdvancedOpen(true);
              } else {
                setThinkingMode('on');
                setThinkingEffort(v as BenchLocalEffortValue);
              }
              setSelectedPresetKey('custom');
            }}
          >
            {canToggleThinking && (
              <option value="off">
                {formatThinkingTierLabel('off', maxSupportedEffort, '思考：')}
              </option>
            )}
            {canToggleThinking &&
              supportedEfforts.map((tier) => (
                <option key={tier} value={tier}>
                  {formatThinkingTierLabel(tier, maxSupportedEffort, '思考：')}
                </option>
              ))}
            {canToggleThinking && canCustomBudget && (
              <option value="custom">思考：自定义预算</option>
            )}
            <option value="default">思考：跟随题包</option>
          </select>

          <span
            className="chip mono tnum"
            data-testid="bl-effective-timeout"
            data-benchlocal-auto-timeout={String(autoTimeoutSeconds)}
            title={`单题超时按思考档位自动适配：关闭/低/中 300s · 高 600s · 极高 900s（可在高级采样参数中自定义，上限 ${MAX_REQUEST_TIMEOUT}s）`}
            style={{ height: 32, display: 'inline-flex', alignItems: 'center' }}
          >
            超时 {effectiveTimeoutSeconds}s{manualTimeoutSeconds === null ? ' (自动)' : ''}
          </span>

          <select
            className="select"
            aria-label="采样来源"
            style={{ height: 32 }}
            value={samplingSource}
            onChange={(e) => {
              setSamplingSource(e.target.value as 'auto' | 'pack');
              setSelectedPresetKey('custom');
            }}
          >
            <option value="auto">{modelCard ? '模型卡推荐（默认）' : '题包默认'}</option>
            <option value="pack">题包默认</option>
          </select>

          <select
            className="select"
            aria-label="参数方案"
            style={{ height: 32, maxWidth: 200 }}
            value={selectedPresetKey}
            onChange={(e) => handlePresetChange(e.target.value)}
          >
            <option value="default">参数方案：默认</option>
            <option value="custom">参数方案：自定义</option>
            {builtinPresets.length > 0 && (
              <optgroup label="内置方案">
                {builtinPresets.map((p, idx) => (
                  <option key={`b-${p.name}-${idx}`} value={`builtin:${idx}`}>
                    {p.name}
                  </option>
                ))}
              </optgroup>
            )}
            {customPresets.length > 0 && (
              <optgroup label="自定义方案">
                {customPresets.map((p) => (
                  <option key={`s-${p.name}`} value={`saved:${p.name}`}>
                    {p.name}
                  </option>
                ))}
              </optgroup>
            )}
          </select>

          <button
            type="button"
            className={`btn btn-xs${advancedOpen ? ' btn-primary' : ''}`}
            style={{ height: 32 }}
            data-testid="bl-advanced-toggle"
            aria-expanded={advancedOpen}
            onClick={() => setAdvancedOpen((v) => !v)}
          >
            <SlidersHorizontal size={12} />
            高级采样参数
            {advancedOpen ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
          </button>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <label
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              fontSize: 'var(--text-xs)',
              cursor: 'pointer',
              whiteSpace: 'nowrap',
            }}
          >
            <input
              type="checkbox"
              checked={Boolean(state?.enabled)}
              onChange={() => void handleToggleEnabled()}
            />
            <span>启用 BenchLocal</span>
          </label>

          <input
            ref={importInputRef}
            type="file"
            accept=".json,application/json"
            style={{ display: 'none' }}
            onChange={(e) => void handleImportFile(e)}
          />
          <button
            type="button"
            className="btn btn-xs"
            style={{ height: 30 }}
            onClick={() => importInputRef.current?.click()}
          >
            <Upload size={12} />
            导入报告
          </button>
          <button
            type="button"
            className="btn btn-xs"
            style={{ height: 30 }}
            disabled={loading}
            onClick={() => handleManualRefresh()}
          >
            <RefreshCw size={12} className={loading ? 'spin' : undefined} />
            刷新
          </button>
        </div>
      </div>

      {/* Non-destructive HTTP 401 Session Expired Banner (pauses polling while backend run continues) */}
      {authExpired && (
        <div
          role="alert"
          data-testid="benchlocal-auth-expired-banner"
          data-benchlocal-auth-expired="true"
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 10,
            padding: '10px 14px',
            borderRadius: 'var(--r-md)',
            background: 'var(--warn-soft)',
            border: '1px solid var(--warn-border)',
            color: 'var(--warn)',
            fontSize: 'var(--text-xs)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <AlertTriangle size={15} style={{ flexShrink: 0 }} />
            <span style={{ fontWeight: 500 }}>
              登录会话已过期，后台评测仍在继续运行，请重新登录查看实时进度
            </span>
          </div>
          <button
            type="button"
            className="btn btn-xs btn-primary"
            data-testid="benchlocal-relogin-btn"
            data-benchlocal-relogin="true"
            disabled={reloginBusy}
            onClick={() => void handleRelogin()}
          >
            {reloginBusy ? '正在验证…' : '重新登录'}
          </button>
        </div>
      )}

      {/* Row 2 — Collapsible Advanced Sampling & Preset Manager (HIDDEN by default) */}
      {advancedOpen && (
        <div
          className="chart-card"
          data-testid="bl-advanced-panel"
          style={{ background: 'var(--bg-sidebar)', gap: 12 }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
            <span className="chart-card-title">高级采样参数（留空即跟随模型卡 / 题包默认）</span>
            <span className="muted" style={{ fontSize: 'var(--text-xs)' }}>
              {capabilities?.reason || '仅将实际填写的参数写入评测请求'}
            </span>
          </div>

          <div className="bl-sampling-grid" data-testid="bl-sampling-grid">
            {SAMPLING_META.map((field) => (
              <label key={field.key} className="field">
                <span className="field-label" style={{ fontSize: 'var(--text-xs)' }} title={field.key}>
                  {field.label}
                </span>
                <input
                  type="number"
                  step={field.step}
                  min={field.min}
                  max={field.max}
                  data-testid={field.key === 'request_timeout_seconds' ? 'bl-timeout-input' : undefined}
                  className="input mono tnum"
                  style={{ height: 32 }}
                  placeholder={getPlaceholder(field.key, field.placeholder)}
                  value={samplingForm[field.key]}
                  onChange={(e) => {
                    const v = e.target.value;
                    setSamplingForm((prev) => ({ ...prev, [field.key]: v }));
                    setSelectedPresetKey('custom');
                  }}
                />
              </label>
            ))}
          </div>

          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 8,
              flexWrap: 'wrap',
              borderTop: '1px solid var(--border-hairline)',
              paddingTop: 10,
            }}
          >
            <input
              className="input"
              style={{ width: 220, height: 30 }}
              placeholder="自定义方案名称…"
              value={presetNameInput}
              onChange={(e) => setPresetNameInput(e.target.value)}
            />
            <button
              type="button"
              className="btn btn-xs btn-primary"
              style={{ height: 30 }}
              disabled={busyPreset}
              onClick={() => void handleSavePreset()}
            >
              <Save size={12} />
              保存方案
            </button>
            <button
              type="button"
              className="btn btn-xs btn-danger"
              style={{ height: 30 }}
              disabled={busyPreset || !selectedPresetKey.startsWith('saved:')}
              onClick={() => void handleDeletePreset()}
            >
              <Trash2 size={12} />
              删除当前方案
            </button>
            <button
              type="button"
              className="btn btn-xs"
              style={{ height: 30 }}
              onClick={() => {
                setSamplingForm(EMPTY_SAMPLING_FORM);
                thinkingTouchedRef.current = false;
                applyDefaultMaxThinking();
                setSelectedPresetKey('default');
                setPresetNameInput('');
              }}
            >
              清空手填参数
            </button>
          </div>
        </div>
      )}

      {/* Row 3 — 3×3 Chinese Pack Cards (collapsible to 1-line summary when running) */}
      <div className="chart-card" style={{ gap: 10 }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            <span className="chart-card-title">评测题包选择</span>
            <span className="chip mono tnum">
              已选 {selectedPacks.length} 类 · {selectedCaseCount} 题
            </span>
            <button
              type="button"
              className="btn btn-xs"
              onClick={() => setSelectedPacks(defaultIds)}
            >
              默认 {defaultIds.length || 6} 项 ({defaultCaseCount || 95} 题)
            </button>
            <button
              type="button"
              className="btn btn-xs"
              onClick={() => setSelectedPacks(packs.map((p) => p.id))}
            >
              全部 {packs.length || 9} 项 ({totalCaseCount || 165} 题)
            </button>
            <button type="button" className="btn btn-xs" onClick={() => setSelectedPacks([])}>
              清空
            </button>
          </div>

          <button
            type="button"
            className="btn btn-xs"
            onClick={() => setPacksExpanded((v) => !v)}
          >
            {packsExpanded ? '收起题包' : '展开题包'}
            {packsExpanded ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
          </button>
        </div>

        {packsExpanded ? (
          packs.length === 0 ? (
            <div className="muted" style={{ fontSize: 'var(--text-xs)', padding: '6px 0' }}>
              未检测到 BenchLocal 题包清单（catalog.json）。
            </div>
          ) : (
            <div className="bl-pack-grid">
              {packs.map((pack) => {
                const checked = selectedPacks.includes(pack.id);
                const count = packCountOf(pack);
                const rd = state?.readiness?.[pack.id];
                const notReady = rd && !rd.ready;
                return (
                  <label
                    key={pack.id}
                    className={`bl-pack-card${checked ? ' selected' : ''}`}
                    style={{
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 5,
                      padding: '10px 12px',
                      borderRadius: 'var(--r-md)',
                      border: `1px solid ${checked ? 'var(--accent-border)' : 'var(--border-hairline)'}`,
                      background: checked ? 'var(--accent-soft)' : 'var(--bg-elevated)',
                      cursor: 'pointer',
                      minWidth: 0,
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: 7, minWidth: 0 }}>
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => togglePack(pack.id)}
                        style={{ margin: 0, flexShrink: 0 }}
                      />
                      <span className="ellipsis" style={{ fontWeight: 600, fontSize: 'var(--text-sm)' }}>
                        {packLabelOf(pack)}
                      </span>
                      <span className="muted mono ellipsis" style={{ fontSize: 'var(--text-xs)', flex: 1 }}>
                        {pack.name || pack.id}
                      </span>
                      <span className="chip mono tnum" style={{ flexShrink: 0 }}>
                        {count} 题
                      </span>
                    </div>
                    {pack.description && (
                      <div
                        className="secondary"
                        style={{
                          fontSize: 'var(--text-xs)',
                          lineHeight: 1.45,
                          display: '-webkit-box',
                          WebkitLineClamp: 2,
                          WebkitBoxOrient: 'vertical',
                          overflow: 'hidden',
                        }}
                      >
                        {pack.description}
                      </div>
                    )}
                    {notReady && (
                      <div
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: 4,
                          fontSize: 'var(--text-xs)',
                          color: 'var(--warn)',
                        }}
                      >
                        <AlertTriangle size={12} />
                        <span className="ellipsis">{rd.reason || rd.mode || '环境未就绪'}</span>
                      </div>
                    )}
                  </label>
                );
              })}
            </div>
          )
        ) : (
          <div className="secondary" style={{ fontSize: 'var(--text-xs)' }}>
            已选：{packs.filter((p) => selectedPacks.includes(p.id)).map(packLabelOf).join('、') || '无'}
          </div>
        )}
      </div>

      {/* Row 4 — 3-Dropdown History & Comparison Bar */}
      <div className="chart-card" style={{ gap: 10 }}>
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
            gap: 10,
          }}
        >
          <label className="field" style={{ minWidth: 0 }}>
            <span className="field-label" style={{ fontSize: 'var(--text-xs)' }}>
              当前记录
            </span>
            <select
              className="select"
              style={{ height: 32, width: '100%' }}
              value={currentId}
              onChange={(e) => {
                setCurrentId(e.target.value);
                setRenaming(false);
              }}
            >
              <option value="">{jobs.length === 0 ? '暂无评测记录' : '请选择当前记录'}</option>
              {jobs.map((j) => (
                <option key={j.id} value={j.id}>
                  {optionLabel(j)}
                </option>
              ))}
            </select>
          </label>

          <label className="field" style={{ minWidth: 0 }}>
            <span className="field-label" style={{ fontSize: 'var(--text-xs)' }}>
              对照一
            </span>
            <select
              className="select"
              style={{ height: 32, width: '100%' }}
              value={compareOneId}
              onChange={(e) => {
                const next = e.target.value;
                if (next) attemptedCompareIdsRef.current.delete(next);
                setCompareOneId(next);
              }}
            >
              <option value="">不作对照</option>
              {jobs.map((j) => (
                <option key={j.id} value={j.id}>
                  {optionLabel(j)}
                </option>
              ))}
            </select>
          </label>

          <label className="field" style={{ minWidth: 0 }}>
            <span className="field-label" style={{ fontSize: 'var(--text-xs)' }}>
              对照二
            </span>
            <select
              className="select"
              style={{ height: 32, width: '100%' }}
              value={compareTwoId}
              onChange={(e) => {
                const next = e.target.value;
                if (next) attemptedCompareIdsRef.current.delete(next);
                setCompareTwoId(next);
              }}
            >
              <option value="">不作对照</option>
              {jobs.map((j) => (
                <option key={j.id} value={j.id}>
                  {optionLabel(j)}
                </option>
              ))}
            </select>
          </label>
        </div>

        {/* Unified Action Bar for Current Record */}
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            {renaming ? (
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <input
                  className="input"
                  style={{ height: 28, width: 220, fontSize: 'var(--text-xs)' }}
                  value={renameText}
                  onChange={(e) => setRenameText(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') void handleRenameSubmit();
                    if (e.key === 'Escape') setRenaming(false);
                  }}
                  autoFocus
                />
                <button type="button" className="btn btn-xs btn-primary" onClick={() => void handleRenameSubmit()}>
                  <Check size={12} />
                  保存
                </button>
                <button type="button" className="btn btn-xs" onClick={() => setRenaming(false)}>
                  取消
                </button>
              </div>
            ) : (
              <>
                <span style={{ fontWeight: 600, fontSize: 'var(--text-sm)' }}>
                  {currentRecord ? reportLabel(currentRecord) : '未选择记录'}
                </span>
                {currentRecord && (
                  <>
                    <span className="chip mono">{thinkingBadge(currentRecord)}</span>
                    <span
                      className={`chip mono ${
                        isDoneState(currentRecord.state)
                          ? 'chip-ok'
                          : activeIsRunning
                            ? 'chip-accent'
                            : 'chip-warn'
                      }`}
                    >
                      {STATE_LABELS[(currentRecord.state || '').toLowerCase()] || currentRecord.state || '未知'}
                    </span>
                  </>
                )}
              </>
            )}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
            <button
              type="button"
              className="btn btn-xs"
              disabled={!currentRecord}
              onClick={() => {
                setRenameText(currentRecord?.name || '');
                setRenaming(true);
              }}
            >
              <Edit2 size={12} />
              重命名
            </button>
            <button
              type="button"
              className="btn btn-xs"
              disabled={!currentRecord || activeRunning || !state?.currentModel?.running || busyStart || busyResume}
              onClick={() => void handleReplay()}
            >
              <RotateCcw size={12} />
              按同方案复测
            </button>
            {canShowResume && resumeInfo && (
              <button
                type="button"
                className="btn btn-xs btn-primary"
                data-benchlocal-resume="true"
                data-testid="benchlocal-resume-btn"
                disabled={resumeDisabled || busyResume || busyStart}
                title={
                  resumeDisabledReason ||
                  `已完成 ${resumeInfo.completed}/${resumeInfo.total} 题 · 断点续跑（原地恢复并跳过已完成题目）`
                }
                onClick={() => void handleResume()}
              >
                <Play size={12} />
                <span>继续未完成题（断点续跑）</span>
                <span className="mono tnum" style={{ opacity: 0.9 }}>
                  已完成 {resumeInfo.completed}/{resumeInfo.total} 题
                </span>
              </button>
            )}
            {!canShowResume && repairPlan && (
              <button
                type="button"
                className="btn btn-xs btn-primary"
                disabled={repairDisabled || busyStart || busyResume}
                title={Object.values(repairPlan.scenarioSelection).flat().join('、')}
                onClick={() => void handleRepair()}
              >
                <Wrench size={12} />
                补跑缺失与错误 ({repairPlan.count} 题)
              </button>
            )}
            <select
              className="select"
              aria-label="导出格式"
              style={{ height: 28, fontSize: 'var(--text-xs)' }}
              value={exportFormat}
              onChange={(e) => setExportFormat(e.target.value as 'json' | 'detailed' | 'csv')}
            >
              <option value="json">标准 JSON</option>
              <option value="detailed">详细 JSON</option>
              <option value="csv">CSV 逐题表</option>
            </select>
            <button
              type="button"
              className="btn btn-xs"
              disabled={!currentRecord}
              onClick={() => void handleExport()}
            >
              <Download size={12} />
              导出
            </button>
            <button
              type="button"
              className="btn btn-xs btn-danger"
              disabled={!currentRecord}
              onClick={() => setDeleteOpen(true)}
            >
              <Trash2 size={12} />
              删除
            </button>
          </div>
        </div>
      </div>

      {/* Row 5 — Live Progress Bar + Streaming Token Counter + Comparability Warning */}
      {activeIsRunning && currentRecord && (
        <div
          className="chart-card"
          data-testid="benchlocal-live-progress"
          style={{ borderColor: 'var(--accent-border)', gap: 8 }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, fontSize: 'var(--text-sm)' }}>
            <span style={{ fontWeight: 600 }}>正在执行：{reportLabel(currentRecord)}</span>
            <span className="mono tnum">
              {progDone} / {progTotal} 题 ({progPct}%)
            </span>
          </div>
          <div className="job-progress">
            <div className="job-progress-bar" style={{ width: `${progPct}%` }} />
          </div>
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              flexWrap: 'wrap',
              gap: 8,
              fontSize: 'var(--text-xs)',
            }}
          >
            <div
              style={{ display: 'inline-flex', alignItems: 'center', gap: 6, minWidth: 0 }}
              data-benchlocal-running-case={liveForCurrentRun?.scenarioId || ''}
            >
              <RefreshCw size={12} className={!authExpired ? 'spin' : undefined} style={{ color: 'var(--accent-text)', flexShrink: 0 }} />
              {liveForCurrentRun?.scenarioId ? (
                <span className="ellipsis">
                  当前题目：
                  <strong>
                    {(() => {
                      const p = liveForCurrentRun.packId
                        ? packs.find((x) => x.id === liveForCurrentRun.packId)
                        : null;
                      return p ? `${packLabelOf(p)} · ` : '';
                    })()}
                  </strong>
                  <span className="mono">{liveForCurrentRun.scenarioId}</span>
                </span>
              ) : (
                <span className="secondary">正在准备题包环境与推理上下文…</span>
              )}
            </div>

            <div
              style={{ display: 'inline-flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}
              data-testid="benchlocal-live-tokens"
              data-benchlocal-live-tokens={
                typeof liveForCurrentRun?.liveTokens === 'number'
                  ? String(liveForCurrentRun.liveTokens)
                  : ''
              }
            >
              {typeof liveForCurrentRun?.liveTokens === 'number' && (
                <span className="chip chip-accent mono tnum">
                  流式输出 {liveForCurrentRun.liveTokens} tokens
                </span>
              )}
              {typeof liveForCurrentRun?.elapsedMs === 'number' && (
                <span className="chip mono tnum">
                  单题耗时 {fmtDuration(liveForCurrentRun.elapsedMs)}
                </span>
              )}
              {typeof liveForCurrentRun?.ttftMs === 'number' && (
                <span className="chip mono tnum">
                  TTFT {fmtDuration(liveForCurrentRun.ttftMs)}
                </span>
              )}
              {typeof liveForCurrentRun?.attempts === 'number' && liveForCurrentRun.attempts > 1 && (
                <span className="chip chip-warn mono tnum">
                  第 {liveForCurrentRun.attempts} 次尝试
                </span>
              )}
            </div>
          </div>
        </div>
      )}

      {compWarning && (
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            padding: '9px 14px',
            borderRadius: 'var(--r-md)',
            background: 'var(--warn-soft)',
            border: '1px solid var(--warn-border)',
            color: 'var(--warn)',
            fontSize: 'var(--text-xs)',
          }}
        >
          <AlertTriangle size={14} />
          <span>可比性提示：{compWarning}。对比结果仅供参考。</span>
        </div>
      )}

      {/* Row 6 — Overview Split (9-Axis Radar + Side-by-Side Score Table) */}
      <div className="bl-overview-grid" style={{ alignItems: 'stretch' }}>
        <div className="chart-card">
          <div className="chart-card-head">
            <span className="chart-card-title">能力雷达对比（缺测不计零分）</span>
          </div>
          <RadarChart axes={radarAxes} runs={radarRuns} />
        </div>

        <div className="chart-card" style={{ minWidth: 0 }}>
          <div className="chart-card-head">
            <span className="chart-card-title">分项得分对照</span>
            <span className="muted" style={{ fontSize: 'var(--text-xs)' }}>
              {comparedRuns.length > 1 ? '每项最高分已醒目标注（并列同标）' : '选择对照记录后自动标注每项最高分'}
            </span>
          </div>
          <div className="data-table-wrap">
            <table className="data-table" data-testid="benchlocal-score-compare-table">
              <thead>
                <tr>
                  <th>测试项目</th>
                  {(
                    [
                      ['当前', COMPARE_COLORS[0], currentRecord],
                      ...(compareOneRecord ? ([['对照一', COMPARE_COLORS[1], compareOneRecord]] as const) : []),
                      ...(compareTwoRecord ? ([['对照二', COMPARE_COLORS[2], compareTwoRecord]] as const) : []),
                    ] as ReadonlyArray<
                      readonly [string, string, BenchLocalJobDetail | BenchLocalJobSummary | null]
                    >
                  ).map(([slotLabel, color, rec]) => {
                    const primaryName = rec
                      ? asStr(rec.name) || asStr(rec.model?.name) || reportLabel(rec)
                      : '';
                    const modelName = rec
                      ? asStr(rec.model?.name) || asStr(rec.model?.profileName) || ''
                      : '';
                    const dedupModel =
                      modelName && modelName !== primaryName ? modelName : '';
                    const badge = rec ? thinkingBadge(rec) : '';
                    const subLine = [dedupModel, badge].filter(Boolean).join(' · ');
                    const fullTitle = [slotLabel, primaryName, subLine]
                      .filter(Boolean)
                      .join(' · ');
                    return (
                      <th key={slotLabel} className="num bl-compare-th" title={fullTitle}>
                        <div className="bl-compare-th-wrap">
                          <span className="bl-compare-th-main">
                            <span
                              className="bl-series-dot"
                              style={{ background: color }}
                              aria-hidden="true"
                            />
                            <span className="bl-compare-th-slot">{slotLabel}</span>
                            {primaryName && (
                              <span className="bl-compare-th-name">· {primaryName}</span>
                            )}
                          </span>
                          {subLine && <span className="bl-compare-th-sub">{subLine}</span>}
                        </div>
                      </th>
                    );
                  })}
                </tr>
              </thead>
              <tbody>
                {overviewPacks.length === 0 ? (
                  <tr>
                    <td
                      colSpan={1 + 1 + (compareOneRecord ? 1 : 0) + (compareTwoRecord ? 1 : 0)}
                      className="muted"
                      style={{ textAlign: 'center', padding: 18 }}
                    >
                      暂无题包数据
                    </td>
                  </tr>
                ) : (
                  overviewPacks.map((p) => {
                    const s0 = packScoreInJob(currentRecord, p.id);
                    const s1 = compareOneRecord ? packScoreInJob(compareOneRecord, p.id) : null;
                    const s2 = compareTwoRecord ? packScoreInJob(compareTwoRecord, p.id) : null;
                    const rowScores: Array<number | null> = [s0];
                    if (compareOneRecord) rowScores.push(s1);
                    if (compareTwoRecord) rowScores.push(s2);
                    const tenths = rowScores.map((v) =>
                      typeof v === 'number' && Number.isFinite(v) ? Math.round(v * 10) : null,
                    );
                    const validTenths = tenths.filter((v): v is number => v !== null);
                    const maxTenths = validTenths.length >= 2 ? Math.max(...validTenths) : null;
                    const winnerCount = maxTenths !== null ? tenths.filter((v) => v === maxTenths).length : 0;
                    return (
                      <tr key={p.id}>
                        <td>
                          <span style={{ fontWeight: 500 }}>{packLabelOf(p)}</span>
                        </td>
                        {rowScores.map((val, idx) => {
                          const hasVal = typeof val === 'number' && Number.isFinite(val);
                          const isBest = maxTenths !== null && tenths[idx] === maxTenths && hasVal;
                          return (
                            <td
                              key={idx}
                              className="num mono tnum"
                              style={idx === 0 ? { fontWeight: 600 } : undefined}
                            >
                              {isBest && val !== null ? (
                                <span
                                  className="bl-score-cell is-best"
                                  title={winnerCount > 1 ? '本项目并列最高分' : '本项目最高分'}
                                >
                                  {val.toFixed(1)}
                                </span>
                              ) : (
                                <span className="bl-score-cell">{hasVal && val !== null ? val.toFixed(1) : '—'}</span>
                              )}
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Row 7 — Full 20-Column Per-Case Matrix */}
      <div className="chart-card" style={{ gap: 10 }}>
        <div className="chart-card-head">
          <span className="chart-card-title">逐题结果矩阵（每排固定 20 题 · 点击单元格查看完整诊断）</span>
          <div className="chart-card-legend" style={{ flexWrap: 'wrap' }}>
            {[
              ['st-pass', '通过', 'var(--ok)'],
              ['st-partial', '部分得分', 'var(--warn)'],
              ['st-fail', '未通过', 'var(--danger)'],
              ['st-error', '执行异常', '#ea580c'],
              ['st-running', '测试中', 'var(--accent)'],
              ['st-missing', '未测', 'var(--bg-hover)'],
            ].map(([cls, label, bg]) => (
              <span key={cls} style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                <span style={{ width: 10, height: 10, borderRadius: 2, background: bg }} />
                {label}
              </span>
            ))}
          </div>
        </div>

        <div className="bl-matrix-wrap" style={{ overflowX: 'auto', minWidth: 0 }}>
          {packs.length === 0 ? (
            <div className="empty-state" style={{ padding: 24 }}>
              暂无题包清单。
            </div>
          ) : (
            <table className="bl-matrix-table" style={{ width: '100%', minWidth: 960, borderCollapse: 'collapse' }}>
              <thead>
                <tr>
                  <th style={{ textAlign: 'left', padding: '6px 8px', width: 170 }}>测试项目</th>
                  <th style={{ textAlign: 'right', padding: '6px 8px', width: 64 }}>得分</th>
                  <th colSpan={20} style={{ textAlign: 'left', padding: '6px 8px' }}>
                    逐题编号与耗时
                  </th>
                </tr>
              </thead>
              {packs.map((pack) => {
                const suite = currentSuites.find((s) => s.id === pack.id);
                const count = packCountOf(pack);
                const rows = Math.max(1, Math.ceil(count / 20));
                const inSelection = currentRecord
                  ? !currentRecord.selection || currentRecord.selection.includes(pack.id)
                  : selectedPacks.includes(pack.id);
                const metas = suite?.scenarios && suite.scenarios.length > 0 ? suite.scenarios : pack.scenarios || [];
                const executedInSuite = suite
                  ? suite.results.filter((r) => {
                      const raw = (r.status || '').toLowerCase();
                      const k = normalizeStatusKey(raw);
                      return k !== 'missing' && k !== 'running' && raw !== 'cancelled';
                    }).length
                  : 0;
                const doneCount =
                  suite && suite.results.length > 0 ? executedInSuite : (suite?.done ?? 0);

                return (
                  <tbody key={pack.id} data-suite={pack.id}>
                    {Array.from({ length: rows }).map((_, line) => (
                      <tr key={`${pack.id}-${line}`}>
                        {line === 0 && (
                          <>
                            <th
                              rowSpan={rows}
                              style={{
                                textAlign: 'left',
                                verticalAlign: 'middle',
                                padding: '4px 8px',
                                fontWeight: 600,
                                fontSize: 'var(--text-xs)',
                              }}
                            >
                              <div className="ellipsis">{packLabelOf(pack)}</div>
                              <div className="muted mono tnum" style={{ fontWeight: 400, fontSize: 'var(--text-xs)' }}>
                                {inSelection ? `${doneCount}/${count}` : '未选择'}
                              </div>
                            </th>
                            <td
                              rowSpan={rows}
                              className="mono tnum"
                              style={{
                                textAlign: 'right',
                                verticalAlign: 'middle',
                                padding: '4px 8px',
                                fontWeight: 600,
                                fontSize: 'var(--text-xs)',
                              }}
                            >
                              {fmtScore(suite?.score ?? packScoreInJob(currentRecord, pack.id))}
                            </td>
                          </>
                        )}
                        {Array.from({ length: 20 }).map((__, slot) => {
                          const idx = line * 20 + slot;
                          if (idx >= count) {
                            return <td key={slot} style={{ padding: 2 }} />;
                          }
                          const meta = metas[idx];
                          const sid = meta?.id || `${pack.id}-${String(idx + 1).padStart(2, '0')}`;
                          const res =
                            suite?.results.find((r) => r.scenarioId === sid) ||
                            (!meta?.id && suite && suite.results.length === count ? suite.results[idx] : undefined);
                          const isLiveCell =
                            activeIsRunning &&
                            ((liveForCurrentRun?.packId === pack.id &&
                              liveForCurrentRun?.scenarioId === sid) ||
                              suite?.current === sid);
                          const rawState = isLiveCell ? 'running' : res?.status || 'missing';
                          const st = normalizeStatusKey(rawState);
                          const numLabel = String(idx + 1).padStart(2, '0');
                          const liveCellTokens =
                            isLiveCell && typeof liveForCurrentRun?.liveTokens === 'number'
                              ? liveForCurrentRun.liveTokens
                              : null;
                          const liveCellElapsed =
                            isLiveCell && typeof liveForCurrentRun?.elapsedMs === 'number'
                              ? liveForCurrentRun.elapsedMs
                              : null;
                          const durLabel = isLiveCell
                            ? liveCellTokens !== null && liveCellTokens > 0
                              ? `${liveCellTokens}t`
                              : liveCellElapsed !== null
                                ? fmtDuration(liveCellElapsed)
                                : '…'
                            : res?.durationMs
                              ? fmtDuration(res.durationMs)
                              : '—';
                          const scVal = isLiveCell ? null : packResultScore(res);
                          const activeCell =
                            drawerCase?.packId === pack.id && drawerCase?.scenarioId === (res?.scenarioId || sid);

                          const fallbackBg =
                            st === 'pass'
                              ? 'var(--ok-soft)'
                              : st === 'partial'
                                ? 'var(--warn-soft)'
                                : st === 'fail'
                                  ? 'var(--danger-soft)'
                                  : st === 'error'
                                    ? 'rgba(234, 88, 12, 0.16)'
                                    : st === 'running'
                                      ? 'var(--accent-soft)'
                                      : 'var(--bg-hover)';
                          const fallbackColor =
                            st === 'pass'
                              ? 'var(--ok)'
                              : st === 'partial'
                                ? 'var(--warn)'
                                : st === 'fail'
                                  ? 'var(--danger)'
                                  : st === 'error'
                                    ? '#ea580c'
                                    : st === 'running'
                                      ? 'var(--accent-text)'
                                      : 'var(--text-muted)';

                          return (
                            <td key={slot} style={{ padding: 2 }}>
                              <button
                                type="button"
                                className={`bl-cell st-${st}${activeCell ? ' active' : ''}`}
                                title={`${packLabelOf(pack)} · ${sid}${meta?.title ? ` · ${meta.title}` : ''} · ${isLiveCell ? '正在测试' : outcomeLabel(res, st)}${liveCellTokens !== null ? ` · 已输出 ${liveCellTokens} tokens` : ''}${liveCellElapsed !== null ? ` · 已耗时 ${fmtDuration(liveCellElapsed)}` : ''}${scVal !== null ? ` · ${scVal.toFixed(1)}分` : ''}`}
                                onClick={() => {
                                  setCaseTraceReloadSeq(0);
                                  setDrawerCase({
                                    packId: pack.id,
                                    scenarioId: res?.scenarioId || sid,
                                  });
                                }}
                                style={{
                                  width: '100%',
                                  minWidth: 40,
                                  height: 34,
                                  padding: '2px 2px',
                                  borderRadius: 4,
                                  border: activeCell
                                    ? '2px solid var(--accent)'
                                    : '1px solid var(--border-hairline)',
                                  background: fallbackBg,
                                  color: fallbackColor,
                                  cursor: 'pointer',
                                  display: 'flex',
                                  flexDirection: 'column',
                                  alignItems: 'center',
                                  justifyContent: 'center',
                                  lineHeight: 1.05,
                                  fontSize: 12,
                                }}
                              >
                                <span className="mono tnum" style={{ fontWeight: 600, fontSize: 11 }}>
                                  {numLabel}
                                </span>
                                <span className="mono tnum" style={{ fontSize: 10, opacity: 0.85 }}>
                                  {durLabel === '—' ? '·' : durLabel}
                                </span>
                              </button>
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                );
              })}
            </table>
          )}
        </div>
      </div>

      {/* Row 8 — Scenario Diagnostic Slide-Over Drawer */}
      {drawerCase && drawerInfo && (
        <div className="slide-drawer-backdrop" onClick={() => setDrawerCase(null)}>
          <div
            className="slide-drawer wide"
            onClick={(e) => e.stopPropagation()}
            data-testid="benchlocal-case-drawer"
          >
            <div className="slide-drawer-header">
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
                <span className="chip">{drawerInfo.pack ? packLabelOf(drawerInfo.pack) : drawerCase.packId}</span>
                <span className="mono ellipsis" style={{ fontWeight: 600 }}>
                  {drawerCase.scenarioId}
                </span>
                <span
                  className={`chip ${
                    normalizeStatusKey(drawerInfo.result?.status) === 'pass'
                      ? 'chip-ok'
                      : normalizeStatusKey(drawerInfo.result?.status) === 'partial'
                        ? 'chip-warn'
                        : 'chip-danger'
                  }`}
                >
                  {outcomeLabel(drawerInfo.result, drawerInfo.result?.status || 'missing')}
                </span>
              </div>
              <div style={{ display: 'flex', gap: 6 }}>
                <button
                  type="button"
                  className="btn btn-xs btn-primary"
                  disabled={busyStart || Boolean(state?.activeId) || !state?.currentModel?.running}
                  onClick={() => void handleRerunCase(drawerCase.packId, drawerCase.scenarioId)}
                >
                  <RotateCcw size={12} />
                  仅重跑此题
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-icon xs"
                  onClick={() => setDrawerCase(null)}
                  aria-label="关闭"
                >
                  <X size={16} />
                </button>
              </div>
            </div>

            <div className="slide-drawer-body" style={{ padding: 18, display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, fontSize: 'var(--text-xs)' }}>
                <span className="chip mono">
                  得分：{fmtScore(packResultScore(drawerInfo.result))} / {drawerInfo.result?.maxScore ?? 100}
                </span>
                {drawerInfo.result?.points !== undefined && (
                  <span className="chip mono">
                    原始点数：{drawerInfo.result.points} / {drawerInfo.result.maxPoints ?? '—'}
                  </span>
                )}
                <span className="chip mono">TTFT：{fmtDuration(drawerInfo.result?.ttftMs)}</span>
                <span className="chip mono">耗时：{fmtDuration(drawerInfo.result?.durationMs)}</span>
                <span className="chip mono">
                  Tokens：{drawerInfo.result?.promptTokens ?? '—'} / {drawerInfo.result?.completionTokens ?? '—'}
                </span>
              </div>

              {activeIsRunning &&
                liveForCurrentRun?.packId === drawerCase.packId &&
                liveForCurrentRun?.scenarioId === drawerCase.scenarioId && (
                  <div
                    className="chart-card"
                    style={{
                      display: 'flex',
                      flexDirection: 'row',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      flexWrap: 'wrap',
                      gap: 8,
                      padding: '10px 14px',
                      borderColor: 'var(--accent-border)',
                      background: 'var(--accent-soft)',
                      fontSize: 'var(--text-xs)',
                    }}
                  >
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontWeight: 600 }}>
                      <RefreshCw size={12} className={!authExpired ? 'spin' : undefined} />
                      该题正在实时生成中，完成后将自动加载完整请求与评分日志
                    </span>
                    <span className="mono tnum">
                      {typeof liveForCurrentRun.liveTokens === 'number'
                        ? `已生成 ${liveForCurrentRun.liveTokens} tokens`
                        : ''}
                      {typeof liveForCurrentRun.liveTokens === 'number' &&
                      typeof liveForCurrentRun.elapsedMs === 'number'
                        ? ' · '
                        : ''}
                      {typeof liveForCurrentRun.elapsedMs === 'number'
                        ? `已耗时 ${fmtDuration(liveForCurrentRun.elapsedMs)}`
                        : ''}
                    </span>
                  </div>
                )}

              {drawerInfo.traceLoading && (
                <div
                  className="chart-card"
                  data-testid="benchlocal-case-trace-loading"
                  data-benchlocal-case-loading="true"
                  style={{
                    display: 'flex',
                    flexDirection: 'row',
                    alignItems: 'center',
                    gap: 8,
                    padding: '12px 14px',
                    fontSize: 'var(--text-xs)',
                    color: 'var(--text-secondary)',
                  }}
                >
                  <RefreshCw size={13} className="spin" />
                  <span>正在按需加载单题请求轨迹与原始日志…</span>
                </div>
              )}

              {drawerInfo.traceError && !drawerInfo.traceLoading && (
                <div
                  className="chart-card"
                  data-testid="benchlocal-case-trace-error"
                  style={{
                    display: 'flex',
                    flexDirection: 'row',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    flexWrap: 'wrap',
                    gap: 8,
                    padding: '10px 14px',
                    borderColor: 'var(--warn-border)',
                    background: 'var(--warn-soft)',
                    color: 'var(--warn)',
                    fontSize: 'var(--text-xs)',
                  }}
                >
                  <span>按需加载完整轨迹失败：{drawerInfo.traceError}</span>
                  <button
                    type="button"
                    className="btn btn-xs"
                    onClick={() => setCaseTraceReloadSeq((n) => n + 1)}
                  >
                    <RefreshCw size={11} />
                    重试
                  </button>
                </div>
              )}

              {(drawerInfo.result?.error ||
                drawerInfo.result?.upstreamSummary ||
                normalizeStatusKey(drawerInfo.result?.status) === 'error') && (
                <div className="auth-error">
                  <strong>{outcomeLabel(drawerInfo.result)}：</strong>
                  {drawerInfo.result?.error ||
                    drawerInfo.result?.upstreamSummary ||
                    drawerInfo.result?.summary ||
                    '请查看下方请求记录与原始日志。'}
                </div>
              )}

              {(drawerInfo.meta?.title ||
                drawerInfo.meta?.description ||
                drawerInfo.meta?.promptText ||
                drawerInfo.result?.summary ||
                drawerInfo.result?.note) && (
                <div className="chart-card">
                  <span className="chart-card-title">
                    题目与评分说明{drawerInfo.meta?.title ? ` · ${drawerInfo.meta.title}` : ''}
                  </span>
                  {drawerInfo.meta?.description && (
                    <div style={{ fontSize: 'var(--text-sm)', lineHeight: 1.55 }}>{drawerInfo.meta.description}</div>
                  )}
                  {drawerInfo.meta?.promptText && (
                    <pre className="log-pre" style={{ borderRadius: 'var(--r-sm)', maxHeight: 220 }}>
                      {drawerInfo.meta.promptText}
                    </pre>
                  )}
                  {(drawerInfo.result?.summary || drawerInfo.result?.note) && (
                    <div className="secondary" style={{ fontSize: 'var(--text-xs)', lineHeight: 1.5 }}>
                      {[drawerInfo.result?.summary, drawerInfo.result?.note].filter(Boolean).join('\n')}
                    </div>
                  )}
                </div>
              )}

              {drawerInfo.detailCards.length > 0 && (
                <div className="chart-card">
                  <span className="chart-card-title">题目详情卡片</span>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                    {drawerInfo.detailCards.map((card, idx) => (
                      <div
                        key={idx}
                        style={{
                          padding: 10,
                          borderRadius: 'var(--r-sm)',
                          background: 'var(--bg-sidebar)',
                          border: '1px solid var(--border-hairline)',
                        }}
                      >
                        {(card.title || card.label) && (
                          <div style={{ fontWeight: 600, fontSize: 'var(--text-xs)', marginBottom: 4 }}>
                            {card.title || card.label}
                          </div>
                        )}
                        <div style={{ fontSize: 'var(--text-xs)', whiteSpace: 'pre-wrap', lineHeight: 1.5 }}>
                          {card.content || card.text || ''}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {drawerInfo.result?.checks && drawerInfo.result.checks.length > 0 && (
                <div className="chart-card">
                  <span className="chart-card-title">校验检查项 (Checks)</span>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                    {drawerInfo.result.checks.map((c, idx) => (
                      <div key={idx} className="kv-line" style={{ fontSize: 'var(--text-xs)', gap: 8 }}>
                        <span>{c.name}</span>
                        <span className={`chip ${c.pass ? 'chip-ok' : 'chip-danger'}`}>
                          {c.pass ? 'PASS' : 'FAIL'}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {drawerInfo.result?.evaluation !== undefined && drawerInfo.result?.evaluation !== null && (
                <div className="chart-card">
                  <span className="chart-card-title">评估详情 (Evaluation)</span>
                  <pre className="log-pre" style={{ borderRadius: 'var(--r-sm)', maxHeight: 240 }}>
                    {safeFormat(drawerInfo.result.evaluation)}
                  </pre>
                </div>
              )}

              {drawerInfo.result?.prompt && (
                <div className="chart-card">
                  <span className="chart-card-title">实际提示词 Prompt</span>
                  <pre className="log-pre" style={{ borderRadius: 'var(--r-sm)', maxHeight: 240 }}>
                    {drawerInfo.result.prompt}
                  </pre>
                </div>
              )}

              {drawerInfo.result?.reasoning && (
                <details className="msg-reasoning">
                  <summary>思考过程 Reasoning</summary>
                  <div style={{ marginTop: 6 }}>{drawerInfo.result.reasoning}</div>
                </details>
              )}

              {(drawerInfo.result?.response || drawerInfo.result?.output !== undefined) && (
                <div className="chart-card">
                  <span className="chart-card-title">模型输出 Output</span>
                  <pre className="log-pre" style={{ borderRadius: 'var(--r-sm)', maxHeight: 360 }}>
                    {drawerInfo.result?.output !== undefined && drawerInfo.result?.output !== null
                      ? safeFormat(drawerInfo.result.output)
                      : drawerInfo.result?.response}
                  </pre>
                </div>
              )}

              {drawerInfo.result?.trace !== undefined && drawerInfo.result?.trace !== null && (
                <div className="chart-card">
                  <span className="chart-card-title">执行轨迹 Trace</span>
                  <pre className="log-pre" style={{ borderRadius: 'var(--r-sm)', maxHeight: 320 }}>
                    {safeFormat(drawerInfo.result.trace)}
                  </pre>
                </div>
              )}

              {drawerInfo.result?.toolCalls !== undefined && (
                <div className="chart-card">
                  <span className="chart-card-title">工具调用 Tool Calls</span>
                  <pre className="log-pre" style={{ borderRadius: 'var(--r-sm)', maxHeight: 240 }}>
                    {safeFormat(drawerInfo.result.toolCalls)}
                  </pre>
                </div>
              )}

              {drawerInfo.result?.requests && drawerInfo.result.requests.length > 0 && (
                <details className="chart-card">
                  <summary style={{ cursor: 'pointer', fontWeight: 600, fontSize: 'var(--text-sm)' }}>
                    实际模型请求与响应 (Requests · {drawerInfo.result.requests.length} 条)
                  </summary>
                  <pre className="log-pre" style={{ marginTop: 8, borderRadius: 'var(--r-sm)', maxHeight: 360 }}>
                    {safeFormat(drawerInfo.result.requests)}
                  </pre>
                </details>
              )}

              {drawerInfo.result?.tokenUsage !== undefined && drawerInfo.result?.tokenUsage !== null && (
                <details className="chart-card">
                  <summary style={{ cursor: 'pointer', fontWeight: 600, fontSize: 'var(--text-sm)' }}>
                    Token 用量明细
                  </summary>
                  <pre className="log-pre" style={{ marginTop: 8, borderRadius: 'var(--r-sm)', maxHeight: 200 }}>
                    {safeFormat(drawerInfo.result.tokenUsage)}
                  </pre>
                </details>
              )}

              {drawerInfo.result?.rawLog && (
                <details className="chart-card">
                  <summary style={{ cursor: 'pointer', fontWeight: 600, fontSize: 'var(--text-sm)' }}>
                    原始执行日志 (rawLog)
                  </summary>
                  <pre className="log-pre" style={{ marginTop: 8, borderRadius: 'var(--r-sm)', maxHeight: 320 }}>
                    {drawerInfo.result.rawLog}
                  </pre>
                </details>
              )}
            </div>
          </div>
        </div>
      )}

      <ConfirmDialog
        open={deleteOpen}
        title="删除评测记录"
        message={`确定要永久删除 BenchLocal 记录「${reportLabel(currentRecord)}」吗？`}
        confirmLabel="删除"
        danger
        busy={deleteBusy}
        onConfirm={() => void handleDeleteConfirm()}
        onCancel={() => setDeleteOpen(false)}
      />
    </div>
  );
};
