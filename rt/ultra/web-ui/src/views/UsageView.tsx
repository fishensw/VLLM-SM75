import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Brain,
  ChevronLeft,
  ChevronRight,
  Clock,
  Database,
  Download,
  Gauge,
  Layers,
  RefreshCw,
  RotateCcw,
  Search,
  ShieldCheck,
  Wrench,
  X,
  Zap,
} from 'lucide-react';
import { api } from '../api/client';
import type {
  ApiKeyRow,
  PublicUser,
  UsageConversationBreakdown,
  UsageDailyByModelItem,
  UsageKeyBreakdown,
  UsageKpis,
  UsageModelBreakdown,
  UsageRange,
  UsageRow,
  UsageSource,
  UsageSourceBreakdown,
  UsageSummaryResponse,
  UsageUserBreakdown,
} from '../api/types';
import { useApp } from '../state/AppContext';
import '../styles/usage-b8.css';

type InsightKey = 'speed' | 'latency' | 'thinking' | 'cache' | 'tools' | 'reliability';
type DailyChartMode = 'model' | 'io';
type ConvSortKey = 'tokens' | 'duration' | 'faults';

const DONUT_COLORS = [
  'var(--ub8-c1)',
  'var(--ub8-c2)',
  'var(--ub8-c3)',
  'var(--ub8-c4)',
  'var(--ub8-c5)',
];

const RANGE_OPTIONS: Array<{ key: UsageRange; label: string }> = [
  { key: 'today', label: '今天' },
  { key: '7d', label: '近 7 天' },
  { key: '30d', label: '近 30 天' },
  { key: 'all', label: '全部' },
];

const SOURCE_OPTIONS: Array<{ key: UsageSource; label: string }> = [
  { key: 'all', label: '全部来源' },
  { key: 'workbench', label: '智能体工作台' },
  { key: 'chat', label: '直连对话' },
  { key: 'api', label: '外部 API' },
];

function safeNum(val: unknown, fallback = 0): number {
  return typeof val === 'number' && Number.isFinite(val) ? val : fallback;
}

function clampPct(val: unknown): number {
  return Math.min(100, Math.max(0, safeNum(val)));
}

function fmtInt(val: unknown): string {
  return Math.round(safeNum(val)).toLocaleString('zh-CN');
}

/** Compact Chinese 万 / 亿 formatter matching v0.2.0 dsh-watcher Insights */
function fmtTokensZh(val: unknown): string {
  const n = safeNum(val);
  if (n <= 0) return '0';
  if (n >= 100_000_000) {
    return `${(n / 100_000_000).toFixed(2).replace(/\.00$/, '')} 亿`;
  }
  if (n >= 10_000) {
    return `${(n / 10_000).toFixed(1).replace(/\.0$/, '')} 万`;
  }
  return Math.round(n).toLocaleString('zh-CN');
}

function fmtDuration(msVal: unknown): string {
  const ms = safeNum(msVal);
  if (ms <= 0) return '0ms';
  if (ms >= 60_000) {
    const mins = Math.floor(ms / 60_000);
    const secs = Math.round((ms % 60_000) / 1000);
    return secs > 0 ? `${mins}m ${secs}s` : `${mins}m`;
  }
  if (ms >= 10_000) {
    return `${(ms / 1000).toFixed(1)}s`;
  }
  if (ms >= 1000) {
    return `${(ms / 1000).toFixed(2)}s`;
  }
  return `${Math.round(ms)}ms`;
}

function fmtHours(hoursVal: unknown): string {
  const h = safeNum(hoursVal);
  if (h <= 0) return '0';
  if (h >= 100) return String(Math.round(h));
  return h.toFixed(1).replace(/\.0$/, '');
}

function normalizeEpochMs(ts: number): number {
  const n = safeNum(ts);
  return n > 0 && n < 1e12 ? n * 1000 : n;
}

function localDateKey(ms: number): string {
  const d = new Date(ms);
  const yyyy = d.getFullYear();
  const mm = String(d.getMonth() + 1).padStart(2, '0');
  const dd = String(d.getDate()).padStart(2, '0');
  return `${yyyy}-${mm}-${dd}`;
}

function shortDateTime(ts: number): string {
  const ms = normalizeEpochMs(ts);
  if (ms <= 0) return '—';
  const d = new Date(ms);
  const mm = String(d.getMonth() + 1).padStart(2, '0');
  const dd = String(d.getDate()).padStart(2, '0');
  const hh = String(d.getHours()).padStart(2, '0');
  const mi = String(d.getMinutes()).padStart(2, '0');
  const ss = String(d.getSeconds()).padStart(2, '0');
  return `${mm}-${dd} ${hh}:${mi}:${ss}`;
}

function sourceShortLabel(src: string | undefined): string {
  const s = (src || '').toLowerCase();
  if (s === 'workbench') return '工作台';
  if (s === 'chat') return '直连';
  return 'API';
}

function sourceFullLabel(src: string | undefined): string {
  const s = (src || '').toLowerCase();
  if (s === 'workbench') return '智能体工作台';
  if (s === 'chat') return '直连对话';
  return '外部 API';
}

function sourceCssClass(src: string | undefined): string {
  const s = (src || '').toLowerCase();
  if (s === 'workbench') return 'workbench';
  if (s === 'chat') return 'chat';
  return 'api';
}

function cacheGradeMeta(
  grade: string | undefined,
  hitRate: number,
  promptTokens: number,
): { label: string; cls: string } {
  if (promptTokens <= 0 || grade === 'N/A') {
    return { label: '— · 暂无样本', cls: '' };
  }
  const g = (grade || '').toUpperCase();
  if (g === 'A' || (!g && hitRate >= 70)) {
    return { label: 'A/高 · 命中优秀', cls: 'grade-a' };
  }
  if (g === 'B' || (!g && hitRate >= 45)) {
    return { label: 'B/良 · 命中良好', cls: 'grade-b' };
  }
  if (g === 'C' || (!g && hitRate >= 20)) {
    return { label: 'C/中 · 命中一般', cls: 'grade-c' };
  }
  return { label: 'D/低 · 命中偏低', cls: 'grade-d' };
}

function downloadFile(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function csvCell(val: unknown): string {
  const s = String(val ?? '');
  if (/[",\n\r]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

const EMPTY_KPIS: UsageKpis = {
  totalRequests: 0,
  errorRequests: 0,
  totalTokens: 0,
  promptTokens: 0,
  completionTokens: 0,
  cachedTokens: 0,
  reasoningTokens: 0,
  cacheHitRate: 0,
  cacheHealthGrade: 'N/A',
  activeHours: 0,
  avgTtftMs: 0,
  avgLatencyMs: 0,
  avgDecodeTps: 0,
  toolCalls: 0,
  toolErrors: 0,
  totalToolMs: 0,
  retries: 0,
  trackedConversations: 0,
};

interface DonutSegment {
  model: string;
  isOther?: boolean;
  totalTokens: number;
  requests: number;
  avgDecodeTps: number;
  pct: number;
  color: string;
  dasharray: string;
  dashoffset: number;
}

interface DailyBarEntry {
  date: string;
  label: string;
  isToday: boolean;
  totalTokens: number;
  promptTokens: number;
  completionTokens: number;
  cachedTokens: number;
  requests: number;
  modelSegments: Array<{ model: string; tokens: number; color: string }>;
}

const UsageView: React.FC = () => {
  const { isAdmin, toast } = useApp();

  // Server analytics response
  const [data, setData] = useState<UsageSummaryResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [exporting, setExporting] = useState(false);

  // Reference directories for labels & filter options
  const [users, setUsers] = useState<PublicUser[]>([]);
  const [myKeys, setMyKeys] = useState<ApiKeyRow[]>([]);
  const [knownModels, setKnownModels] = useState<string[]>([]);
  const [knownKeys, setKnownKeys] = useState<UsageKeyBreakdown[]>([]);
  const [knownUsers, setKnownUsers] = useState<UsageUserBreakdown[]>([]);
  const [sourceCountsBaseline, setSourceCountsBaseline] = useState<
    Record<UsageSource, number | null>
  >({
    all: 0,
    workbench: 0,
    chat: 0,
    api: 0,
  });

  // Top Unified Filter State (default range = '7d', source = 'all')
  const [range, setRange] = useState<UsageRange>('7d');
  const [source, setSource] = useState<UsageSource>('all');
  const [modelFilter, setModelFilter] = useState('');
  const [apiKeyFilter, setApiKeyFilter] = useState('');
  const [userIdFilter, setUserIdFilter] = useState('');
  const [searchInput, setSearchInput] = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');

  // Pagination & Interactive UI State
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(50);
  const [activeInsight, setActiveInsight] = useState<InsightKey | null>(null);
  const [hoveredDonutIdx, setHoveredDonutIdx] = useState<number | null>(null);
  const [dailyMode, setDailyMode] = useState<DailyChartMode>('model');
  const [hoveredDayIdx, setHoveredDayIdx] = useState<number | null>(null);
  const [convSort, setConvSort] = useState<ConvSortKey>('tokens');
  const [expandedConvKey, setExpandedConvKey] = useState<string | null>(null);

  const reqSeqRef = useRef(0);
  const sourceCountsFilterKeyRef = useRef('');

  // Debounce search text
  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedSearch(searchInput.trim());
    }, 220);
    return () => window.clearTimeout(timer);
  }, [searchInput]);

  // Reset to page 1 when filters change
  useEffect(() => {
    setPage(1);
  }, [range, source, modelFilter, apiKeyFilter, userIdFilter, debouncedSearch, pageSize]);

  // Load user & personal API key metadata once
  useEffect(() => {
    api
      .listMyApiKeys()
      .then((res) => setMyKeys(res.keys || []))
      .catch(() => {});
    if (!isAdmin) return;
    api
      .listUsers()
      .then((res) => setUsers(res.users || []))
      .catch(() => {});
  }, [isAdmin]);

  // Main server-side SQL aggregated fetch
  const load = useCallback(async () => {
    const seq = ++reqSeqRef.current;
    const effectiveUserId = isAdmin && userIdFilter ? userIdFilter : undefined;
    const nonSourceFilterKey = `${range}|${modelFilter}|${apiKeyFilter}|${effectiveUserId ?? ''}|${debouncedSearch}`;
    const baseParams = {
      range,
      model: modelFilter || undefined,
      apiKeyId: apiKeyFilter || undefined,
      userId: effectiveUserId,
      search: debouncedSearch || undefined,
    };
    setLoading(true);
    try {
      const [res, allSourcesRes] = await Promise.all([
        api.getUsage({
          ...baseParams,
          source: source !== 'all' ? source : undefined,
          page,
          pageSize,
        }),
        source !== 'all'
          ? api
              .getUsage({
                ...baseParams,
                source: 'all',
                page: 1,
                pageSize: 1,
              })
              .catch(() => null)
          : Promise.resolve(null),
      ]);
      if (seq !== reqSeqRef.current) return;
      setData(res);

      // Accumulate selectable dropdown options so active filters never hide sibling choices
      const incomingModels = (res.byModel || []).map((m) => m.model).filter(Boolean);
      if (incomingModels.length > 0) {
        setKnownModels((prev) => {
          const next = new Set(modelFilter === '' ? incomingModels : [...prev, ...incomingModels]);
          return Array.from(next).sort();
        });
      }
      const incomingKeys = (res.byKey || []).filter((k) => Boolean(k.apiKeyId));
      if (incomingKeys.length > 0 || apiKeyFilter === '') {
        setKnownKeys((prev) => {
          const map = new Map<string, UsageKeyBreakdown>();
          if (apiKeyFilter !== '') {
            for (const item of prev) map.set(item.apiKeyId, item);
          }
          for (const item of incomingKeys) map.set(item.apiKeyId, item);
          return Array.from(map.values());
        });
      }
      const incomingUsers = (res.byUser || []).filter((u) => Boolean(u.userId));
      if (incomingUsers.length > 0 || userIdFilter === '') {
        setKnownUsers((prev) => {
          const map = new Map<string, UsageUserBreakdown>();
          if (userIdFilter !== '') {
            for (const item of prev) map.set(item.userId, item);
          }
          for (const item of incomingUsers) map.set(item.userId, item);
          return Array.from(map.values());
        });
      }

      // Keep all 4 source pill counts 100% consistent with active non-source filters (never stale!)
      const summaryForSources = source === 'all' ? res : allSourcesRes;
      if (summaryForSources) {
        const nextCounts: Record<UsageSource, number> = {
          all: safeNum(
            summaryForSources.kpis?.totalRequests,
            safeNum(summaryForSources.totalRequests),
          ),
          workbench: 0,
          chat: 0,
          api: 0,
        };
        for (const s of summaryForSources.bySource || []) {
          const k = (s.source || '').toLowerCase();
          if (k === 'workbench' || k === 'chat' || k === 'api') {
            nextCounts[k] += safeNum(s.requests);
          }
        }
        sourceCountsFilterKeyRef.current = nonSourceFilterKey;
        setSourceCountsBaseline(nextCounts);
      } else {
        const activeCount = safeNum(res.kpis?.totalRequests, safeNum(res.totalRequests));
        const sameFilterWindow = sourceCountsFilterKeyRef.current === nonSourceFilterKey;
        sourceCountsFilterKeyRef.current = nonSourceFilterKey;
        setSourceCountsBaseline((prev) =>
          sameFilterWindow
            ? {
                ...prev,
                [source]: activeCount,
                all: prev.all !== null ? Math.max(prev.all, activeCount) : null,
              }
            : {
                all: null,
                workbench: null,
                chat: null,
                api: null,
                [source]: activeCount,
              },
        );
      }
    } catch (err) {
      if (seq !== reqSeqRef.current) return;
      toast(err instanceof Error ? err.message : '读取使用统计失败', 'error');
    } finally {
      if (seq === reqSeqRef.current) {
        setLoading(false);
      }
    }
  }, [
    range,
    source,
    modelFilter,
    apiKeyFilter,
    isAdmin,
    userIdFilter,
    debouncedSearch,
    page,
    pageSize,
    toast,
  ]);

  useEffect(() => {
    void load();
  }, [load]);

  // Resilient normalized view of UsageSummaryResponse (safe even if partial mock or empty DB)
  const kpis = useMemo<UsageKpis>(() => {
    if (!data) return EMPTY_KPIS;
    if (data.kpis) {
      return {
        totalRequests: safeNum(data.kpis.totalRequests, safeNum(data.totalRequests)),
        errorRequests: safeNum(data.kpis.errorRequests),
        totalTokens: safeNum(
          data.kpis.totalTokens,
          safeNum(data.totalPromptTokens) + safeNum(data.totalCompletionTokens),
        ),
        promptTokens: safeNum(data.kpis.promptTokens, safeNum(data.totalPromptTokens)),
        completionTokens: safeNum(data.kpis.completionTokens, safeNum(data.totalCompletionTokens)),
        cachedTokens: safeNum(data.kpis.cachedTokens, safeNum(data.totalCachedTokens)),
        reasoningTokens: safeNum(data.kpis.reasoningTokens),
        cacheHitRate: clampPct(data.kpis.cacheHitRate),
        cacheHealthGrade: data.kpis.cacheHealthGrade || 'N/A',
        activeHours: safeNum(data.kpis.activeHours),
        avgTtftMs: safeNum(data.kpis.avgTtftMs),
        avgLatencyMs: safeNum(data.kpis.avgLatencyMs),
        avgDecodeTps: safeNum(data.kpis.avgDecodeTps),
        toolCalls: safeNum(data.kpis.toolCalls),
        toolErrors: safeNum(data.kpis.toolErrors),
        totalToolMs: safeNum(data.kpis.totalToolMs),
        retries: safeNum(data.kpis.retries),
        trackedConversations: safeNum(data.kpis.trackedConversations),
      };
    }
    const pt = safeNum(data.totalPromptTokens);
    const ct = safeNum(data.totalCompletionTokens);
    const cached = safeNum(data.totalCachedTokens);
    const hitRate = pt > 0 ? clampPct((cached / pt) * 100) : 0;
    return {
      ...EMPTY_KPIS,
      totalRequests: safeNum(data.totalRequests),
      totalTokens: pt + ct,
      promptTokens: pt,
      completionTokens: ct,
      cachedTokens: cached,
      cacheHitRate: hitRate,
      cacheHealthGrade: pt <= 0 ? 'N/A' : hitRate >= 70 ? 'A' : hitRate >= 45 ? 'B' : hitRate >= 20 ? 'C' : 'D',
    };
  }, [data]);

  const byModel = useMemo<UsageModelBreakdown[]>(() => data?.byModel ?? [], [data]);
  const dailyByModel = useMemo<UsageDailyByModelItem[]>(() => data?.dailyByModel ?? [], [data]);
  const bySource = useMemo<UsageSourceBreakdown[]>(() => data?.bySource ?? [], [data]);
  const conversations = useMemo<UsageConversationBreakdown[]>(() => data?.conversations ?? [], [data]);
  const recentRows = useMemo<UsageRow[]>(() => data?.recent ?? [], [data]);

  // Lookup maps for Users & API Keys
  const userNameMap = useMemo(() => {
    const m = new Map<string, string>();
    for (const u of knownUsers) {
      if (u.userId) m.set(u.userId, u.displayName || u.username || u.userId);
    }
    for (const u of users) {
      m.set(u.id, u.displayName || u.username);
    }
    return m;
  }, [users, knownUsers]);

  const keyNameMap = useMemo(() => {
    const m = new Map<string, string>();
    for (const k of knownKeys) {
      if (k.apiKeyId) {
        m.set(
          k.apiKeyId,
          k.keyPrefix ? `${k.name || k.apiKeyId} (${k.keyPrefix}…)` : k.name || k.apiKeyId,
        );
      }
    }
    for (const k of myKeys) {
      m.set(k.id, k.keyPrefix ? `${k.name} (${k.keyPrefix}…)` : k.name);
    }
    return m;
  }, [myKeys, knownKeys]);

  const modelOptions = useMemo(() => {
    const s = new Set<string>(knownModels);
    for (const m of byModel) if (m.model) s.add(m.model);
    for (const r of recentRows) if (r.model) s.add(r.model);
    if (modelFilter) s.add(modelFilter);
    return Array.from(s).sort();
  }, [knownModels, byModel, recentRows, modelFilter]);

  const apiKeyOptions = useMemo(() => {
    const m = new Map<string, string>();
    for (const k of myKeys) {
      m.set(k.id, k.keyPrefix ? `${k.name} (${k.keyPrefix}…)` : k.name);
    }
    for (const k of knownKeys) {
      if (k.apiKeyId && !m.has(k.apiKeyId)) {
        m.set(
          k.apiKeyId,
          k.keyPrefix ? `${k.name || k.apiKeyId} (${k.keyPrefix}…)` : k.name || k.apiKeyId,
        );
      }
    }
    if (apiKeyFilter && !m.has(apiKeyFilter)) {
      m.set(apiKeyFilter, keyNameMap.get(apiKeyFilter) || apiKeyFilter);
    }
    return Array.from(m.entries());
  }, [myKeys, knownKeys, apiKeyFilter, keyNameMap]);

  const userOptions = useMemo(() => {
    const m = new Map<string, string>();
    for (const u of users) {
      m.set(u.id, u.displayName ? `${u.displayName} (${u.username})` : u.username);
    }
    for (const u of knownUsers) {
      if (u.userId && !m.has(u.userId)) {
        m.set(
          u.userId,
          u.displayName && u.displayName !== u.username
            ? `${u.displayName} (${u.username})`
            : u.displayName || u.username || u.userId,
        );
      }
    }
    if (userIdFilter && !m.has(userIdFilter)) {
      m.set(userIdFilter, userNameMap.get(userIdFilter) || userIdFilter);
    }
    return Array.from(m.entries());
  }, [users, knownUsers, userIdFilter, userNameMap]);

  const hasCustomFilter =
    range !== '7d' ||
    source !== 'all' ||
    Boolean(modelFilter) ||
    Boolean(apiKeyFilter) ||
    Boolean(userIdFilter) ||
    Boolean(searchInput.trim());

  const handleResetFilters = () => {
    setRange('7d');
    setSource('all');
    setModelFilter('');
    setApiKeyFilter('');
    setUserIdFilter('');
    setSearchInput('');
    setDebouncedSearch('');
    setPage(1);
  };

  // ==========================================================================
  // Derived KPI & Leaderboard Analytics
  // ==========================================================================

  const reliabilityPct = useMemo(() => {
    if (kpis.totalRequests <= 0) return 100;
    const okReqs = Math.max(0, kpis.totalRequests - Math.min(kpis.totalRequests, kpis.errorRequests));
    return clampPct((okReqs / kpis.totalRequests) * 100);
  }, [kpis.totalRequests, kpis.errorRequests]);

  const gradeInfo = useMemo(
    () => cacheGradeMeta(kpis.cacheHealthGrade, kpis.cacheHitRate, kpis.promptTokens),
    [kpis.cacheHealthGrade, kpis.cacheHitRate, kpis.promptTokens],
  );

  const tokenMixPcts = useMemo(() => {
    const tot = Math.max(1, kpis.totalTokens);
    if (kpis.totalTokens <= 0) return { prompt: 0, answer: 0, reasoning: 0 };
    const answerTokens = Math.max(0, kpis.completionTokens - kpis.reasoningTokens);
    const reasoningTokens = Math.min(kpis.completionTokens, kpis.reasoningTokens);
    return {
      prompt: clampPct((kpis.promptTokens / tot) * 100),
      answer: clampPct((answerTokens / tot) * 100),
      reasoning: clampPct((reasoningTokens / tot) * 100),
    };
  }, [kpis]);

  // 1. Speed Leaderboard (lowest avgTtftMs > 0, fallback avgLatencyMs > 0)
  const speedModels = useMemo(() => {
    const withSample = byModel
      .filter((m) => safeNum(m.avgTtftMs) > 0 || safeNum(m.avgLatencyMs) > 0)
      .sort((a, b) => {
        const aVal = safeNum(a.avgTtftMs) > 0 ? a.avgTtftMs : a.avgLatencyMs;
        const bVal = safeNum(b.avgTtftMs) > 0 ? b.avgTtftMs : b.avgLatencyMs;
        return aVal - bVal || b.avgDecodeTps - a.avgDecodeTps;
      });
    return withSample;
  }, [byModel]);

  // 2. Latency Bottleneck Leaderboard (highest avgLatencyMs / avgTtftMs)
  const latencyModels = useMemo(() => {
    return [...byModel]
      .filter((m) => safeNum(m.avgLatencyMs) > 0 || safeNum(m.avgTtftMs) > 0)
      .sort(
        (a, b) =>
          safeNum(b.avgLatencyMs) - safeNum(a.avgLatencyMs) ||
          safeNum(b.avgTtftMs) - safeNum(a.avgTtftMs),
      );
  }, [byModel]);

  const totalModelWaitMs = useMemo(
    () => latencyModels.reduce((acc, m) => acc + safeNum(m.avgLatencyMs) * safeNum(m.requests), 0),
    [latencyModels],
  );

  // 3. Deep Thinking Leaderboard (highest reasoningRatio%)
  const thinkingModels = useMemo(() => {
    return [...byModel]
      .filter((m) => safeNum(m.completionTokens) > 0 || safeNum(m.reasoningTokens) > 0)
      .sort(
        (a, b) =>
          safeNum(b.reasoningRatio) - safeNum(a.reasoningRatio) ||
          safeNum(b.reasoningTokens) - safeNum(a.reasoningTokens) ||
          safeNum(b.completionTokens) - safeNum(a.completionTokens),
      );
  }, [byModel]);

  // 4. Cache Master Leaderboard (highest cacheHitRate%)
  const cacheModels = useMemo(() => {
    return [...byModel]
      .filter((m) => safeNum(m.promptTokens) > 0)
      .sort(
        (a, b) =>
          safeNum(b.cacheHitRate) - safeNum(a.cacheHitRate) ||
          safeNum(b.cachedTokens) - safeNum(a.cachedTokens),
      );
  }, [byModel]);

  // 5. Source & Tool Attribution
  const sourceStats = useMemo(() => {
    const base: Record<
      'workbench' | 'chat' | 'api',
      {
        source: 'workbench' | 'chat' | 'api';
        label: string;
        requests: number;
        ttftRequests: number;
        totalTokens: number;
        promptTokens: number;
        completionTokens: number;
        cachedTokens: number;
        avgTtftMs: number;
      }
    > = {
      workbench: {
        source: 'workbench',
        label: '智能体工作台',
        requests: 0,
        ttftRequests: 0,
        totalTokens: 0,
        promptTokens: 0,
        completionTokens: 0,
        cachedTokens: 0,
        avgTtftMs: 0,
      },
      chat: {
        source: 'chat',
        label: '直连对话',
        requests: 0,
        ttftRequests: 0,
        totalTokens: 0,
        promptTokens: 0,
        completionTokens: 0,
        cachedTokens: 0,
        avgTtftMs: 0,
      },
      api: {
        source: 'api',
        label: '外部 API',
        requests: 0,
        ttftRequests: 0,
        totalTokens: 0,
        promptTokens: 0,
        completionTokens: 0,
        cachedTokens: 0,
        avgTtftMs: 0,
      },
    };
    for (const row of bySource) {
      const k = (row.source || '').toLowerCase();
      const target = k === 'workbench' || k === 'chat' ? base[k] : base.api;
      const rowReqs = safeNum(row.requests);
      const rowTtft = safeNum(row.avgTtftMs);
      if (rowReqs > 0 && rowTtft > 0) {
        const nextTtftReqs = target.ttftRequests + rowReqs;
        target.avgTtftMs =
          (target.avgTtftMs * target.ttftRequests + rowTtft * rowReqs) / nextTtftReqs;
        target.ttftRequests = nextTtftReqs;
      }
      target.requests += rowReqs;
      target.totalTokens += safeNum(row.totalTokens);
      target.promptTokens += safeNum(row.promptTokens);
      target.completionTokens += safeNum(row.completionTokens);
      target.cachedTokens += safeNum(row.cachedTokens);
    }
    const list = [base.workbench, base.chat, base.api];
    const tokenSum = list.reduce((s, x) => s + x.totalTokens, 0);
    const reqSum = list.reduce((s, x) => s + x.requests, 0);
    const shares = list.map((item) => ({
      ...item,
      sharePct:
        tokenSum > 0
          ? clampPct((item.totalTokens / tokenSum) * 100)
          : reqSum > 0
            ? clampPct((item.requests / reqSum) * 100)
            : 0,
      hitPct: item.promptTokens > 0 ? clampPct((item.cachedTokens / item.promptTokens) * 100) : 0,
    }));
    return { items: shares, tokenSum, reqSum };
  }, [bySource]);

  const topToolConversations = useMemo(() => {
    return [...conversations]
      .filter((c) => safeNum(c.toolMs) > 0 || safeNum(c.toolCalls) > 0)
      .sort(
        (a, b) =>
          safeNum(b.toolMs) - safeNum(a.toolMs) || safeNum(b.toolCalls) - safeNum(a.toolCalls),
      )
      .slice(0, 5);
  }, [conversations]);

  // 6. Reliability Triage (sorted strictly by toolErrors*100 + retries + errorRequests)
  const triageModels = useMemo(() => {
    return [...byModel]
      .map((m) => ({
        ...m,
        faultScore:
          safeNum(m.toolErrors) * 100 + safeNum(m.retries) + safeNum(m.errorRequests),
      }))
      .filter((m) => m.faultScore > 0)
      .sort((a, b) => b.faultScore - a.faultScore || b.totalTokens - a.totalTokens);
  }, [byModel]);

  const triageConversations = useMemo(() => {
    return [...conversations]
      .map((c) => ({
        ...c,
        faultScore: safeNum(c.toolErrors) * 100 + safeNum(c.retries),
      }))
      .filter((c) => c.faultScore > 0)
      .sort((a, b) => b.faultScore - a.faultScore || b.totalTokens - a.totalTokens);
  }, [conversations]);

  const fastKing = speedModels[0] ?? null;
  const slowKing = latencyModels[0] ?? null;
  const thinkKing =
    thinkingModels.find((m) => safeNum(m.reasoningTokens) > 0) ?? null;
  const cacheKing = cacheModels[0] ?? null;

  // ==========================================================================
  // Section 4A: Donut Segments (Top 4 Models + 其他模型)
  // ==========================================================================

  const { donutSegments, modelColorMap } = useMemo(() => {
    const colorMap = new Map<string, string>();
    if (byModel.length === 0) {
      return { donutSegments: [] as DonutSegment[], modelColorMap: colorMap };
    }
    const ranked = [...byModel].sort(
      (a, b) => safeNum(b.totalTokens) - safeNum(a.totalTokens) || b.requests - a.requests,
    );
    const top4 = ranked.slice(0, 4);
    const rest = ranked.slice(4);

    const groups: Array<{
      model: string;
      isOther?: boolean;
      totalTokens: number;
      requests: number;
      avgDecodeTps: number;
    }> = top4.map((m) => ({
      model: m.model,
      totalTokens: safeNum(m.totalTokens),
      requests: safeNum(m.requests),
      avgDecodeTps: safeNum(m.avgDecodeTps),
    }));

    if (rest.length > 0) {
      const restTokens = rest.reduce((s, m) => s + safeNum(m.totalTokens), 0);
      const restReqs = rest.reduce((s, m) => s + safeNum(m.requests), 0);
      const tpsWeightedDenom = rest.reduce(
        (s, m) => s + (safeNum(m.avgDecodeTps) > 0 ? safeNum(m.requests) : 0),
        0,
      );
      const restTps =
        tpsWeightedDenom > 0
          ? rest.reduce(
              (s, m) =>
                s +
                (safeNum(m.avgDecodeTps) > 0
                  ? safeNum(m.avgDecodeTps) * safeNum(m.requests)
                  : 0),
              0,
            ) / tpsWeightedDenom
          : 0;
      if (restTokens > 0 || restReqs > 0) {
        groups.push({
          model: '其他模型',
          isOther: true,
          totalTokens: restTokens,
          requests: restReqs,
          avgDecodeTps: restTps,
        });
      }
    }

    const totalWeight = groups.reduce((s, g) => s + g.totalTokens, 0);
    const fallbackReqWeight = groups.reduce((s, g) => s + g.requests, 0);
    const denom = totalWeight > 0 ? totalWeight : fallbackReqWeight;

    const radius = 44;
    const circumference = 2 * Math.PI * radius;
    let accumulated = 0;

    const segments: DonutSegment[] =
      denom <= 0
        ? []
        : groups.map((g, idx) => {
            const metric = totalWeight > 0 ? g.totalTokens : g.requests;
            const ratio = clampPct((metric / denom) * 100) / 100;
            const strokeLen =
              idx === groups.length - 1
                ? Math.max(0, circumference - accumulated)
                : ratio * circumference;
            const gapLen = Math.max(0, circumference - strokeLen);
            const offset = -accumulated;
            accumulated += strokeLen;
            const color = DONUT_COLORS[Math.min(idx, DONUT_COLORS.length - 1)];
            if (!g.isOther) {
              colorMap.set(g.model, color);
            }
            return {
              ...g,
              pct: clampPct(ratio * 100),
              color,
              dasharray: `${strokeLen} ${gapLen}`,
              dashoffset: offset,
            };
          });

    return { donutSegments: segments, modelColorMap: colorMap };
  }, [byModel]);

  const activeDonutSeg =
    hoveredDonutIdx !== null && donutSegments[hoveredDonutIdx]
      ? donutSegments[hoveredDonutIdx]
      : null;
  const highlightDonutSeg = activeDonutSeg ?? donutSegments[0] ?? null;

  // ==========================================================================
  // Section 4B: Daily Activity Stacked Bar Chart (7d / 30d / today / all)
  // ==========================================================================

  const dailySeries = useMemo<DailyBarEntry[]>(() => {
    const now = Date.now();
    const todayKey = localDateKey(now);
    const yesterdayKey = localDateKey(now - 86_400_000);

    const byDate = new Map<string, UsageDailyByModelItem>();
    for (const item of dailyByModel) {
      if (item.date) byDate.set(item.date, item);
    }

    let dateKeys: string[] = [];
    if (range === 'today') {
      dateKeys = Array.from(new Set([todayKey, ...byDate.keys()])).sort();
    } else if (range === '7d') {
      const generated: string[] = [];
      for (let i = 6; i >= 0; i--) {
        generated.push(localDateKey(now - i * 86_400_000));
      }
      dateKeys = generated;
    } else if (range === '30d') {
      const generated: string[] = [];
      for (let i = 29; i >= 0; i--) {
        generated.push(localDateKey(now - i * 86_400_000));
      }
      dateKeys = generated;
    } else {
      const existing = Array.from(byDate.keys()).sort();
      if (existing.length === 0) {
        for (let i = 6; i >= 0; i--) {
          dateKeys.push(localDateKey(now - i * 86_400_000));
        }
      } else if (existing.length < 7) {
        const set = new Set(existing);
        for (let i = 6; i >= 0; i--) {
          set.add(localDateKey(now - i * 86_400_000));
        }
        dateKeys = Array.from(set).sort().slice(-30);
      } else {
        dateKeys = existing.slice(-30);
      }
    }

    const totalCols = dateKeys.length;

    return dateKeys.map((date, idx) => {
      const row = byDate.get(date);
      const isToday = date === todayKey;
      const isYesterday = date === yesterdayKey;

      let shortMd = date;
      const parts = date.split('-');
      if (parts.length === 3) {
        shortMd = `${Number(parts[1])}/${Number(parts[2])}`;
      }

      let label = '';
      if (totalCols <= 10) {
        label = isToday ? '今天' : isYesterday ? '昨天' : shortMd;
      } else {
        const showTick =
          isToday ||
          idx === 0 ||
          (idx % 5 === 0 && idx < totalCols - 2) ||
          (isYesterday && totalCols <= 16);
        label = showTick ? (isToday ? '今天' : isYesterday ? '昨天' : shortMd) : '';
      }

      // Group daily model tokens matching donut Top 4 + 其他模型 color palette
      const rawModels = row?.models || {};
      const segMap = new Map<string, { model: string; tokens: number; color: string }>();
      let otherTokens = 0;
      for (const [mName, tokVal] of Object.entries(rawModels)) {
        const tok = safeNum(tokVal);
        if (tok <= 0) continue;
        const mappedColor = modelColorMap.get(mName);
        if (mappedColor) {
          segMap.set(mName, { model: mName, tokens: tok, color: mappedColor });
        } else {
          otherTokens += tok;
        }
      }
      const modelSegments = Array.from(segMap.values()).sort((a, b) => b.tokens - a.tokens);
      if (otherTokens > 0) {
        modelSegments.push({
          model: '其他模型',
          tokens: otherTokens,
          color: DONUT_COLORS[4],
        });
      }

      return {
        date,
        label,
        isToday,
        totalTokens: safeNum(row?.totalTokens),
        promptTokens: safeNum(row?.promptTokens),
        completionTokens: safeNum(row?.completionTokens),
        cachedTokens: safeNum(row?.cachedTokens),
        requests: safeNum(row?.requests),
        modelSegments,
      };
    });
  }, [dailyByModel, range, modelColorMap]);

  const maxDailyTokens = useMemo(
    () => Math.max(1, ...dailySeries.map((d) => d.totalTokens)),
    [dailySeries],
  );

  const hoveredDay =
    hoveredDayIdx !== null && dailySeries[hoveredDayIdx] ? dailySeries[hoveredDayIdx] : null;

  // ==========================================================================
  // Section 5A & 5B: Sorted Top 25 Conversations & Server Pagination
  // ==========================================================================

  const sortedConversations = useMemo(() => {
    return [...conversations]
      .sort((a, b) => {
        if (convSort === 'duration') {
          return (
            safeNum(b.totalDurationMs) - safeNum(a.totalDurationMs) ||
            safeNum(b.totalTokens) - safeNum(a.totalTokens)
          );
        }
        if (convSort === 'faults') {
          const sa = safeNum(a.toolErrors) * 100 + safeNum(a.retries);
          const sb = safeNum(b.toolErrors) * 100 + safeNum(b.retries);
          return sb - sa || safeNum(b.totalTokens) - safeNum(a.totalTokens);
        }
        return (
          safeNum(b.totalTokens) - safeNum(a.totalTokens) ||
          safeNum(b.totalDurationMs) - safeNum(a.totalDurationMs)
        );
      })
      .slice(0, 25);
  }, [conversations, convSort]);

  const maxConvTokens = useMemo(
    () => Math.max(1, ...sortedConversations.map((c) => safeNum(c.totalTokens))),
    [sortedConversations],
  );

  const totalRecentCount = safeNum(data?.totalRecentCount, kpis.totalRequests);
  const effectivePageSize = Math.max(1, safeNum(data?.pageSize, pageSize));
  const totalPages = Math.max(1, Math.ceil(totalRecentCount / effectivePageSize));
  const currentPage = Math.min(Math.max(1, page), totalPages);
  const rowRangeStart = totalRecentCount === 0 ? 0 : (currentPage - 1) * effectivePageSize + 1;
  const rowRangeEnd = Math.min(totalRecentCount, currentPage * effectivePageSize);

  // ==========================================================================
  // Full-Fidelity CSV & JSON Export (Fetches up to 2,500 rows if paginated)
  // ==========================================================================

  const fetchExportRows = useCallback(async (): Promise<UsageRow[]> => {
    if (!data) return [];
    if (totalRecentCount <= recentRows.length && currentPage === 1) {
      return recentRows;
    }
    try {
      const batchSize = 500;
      const maxBatches = Math.min(5, Math.max(1, Math.ceil(totalRecentCount / batchSize)));
      const collected: UsageRow[] = [];
      for (let p = 1; p <= maxBatches; p++) {
        const res = await api.getUsage({
          range,
          source: source !== 'all' ? source : undefined,
          model: modelFilter || undefined,
          apiKeyId: apiKeyFilter || undefined,
          userId: isAdmin && userIdFilter ? userIdFilter : undefined,
          search: debouncedSearch || undefined,
          page: p,
          pageSize: batchSize,
        });
        const chunk = res.recent || [];
        collected.push(...chunk);
        if (chunk.length < batchSize) break;
      }
      return collected.length > 0 ? collected : recentRows;
    } catch {
      return recentRows;
    }
  }, [
    data,
    totalRecentCount,
    recentRows,
    currentPage,
    range,
    source,
    modelFilter,
    apiKeyFilter,
    isAdmin,
    userIdFilter,
    debouncedSearch,
  ]);

  const handleExportCsv = async () => {
    if (!data || exporting) return;
    setExporting(true);
    try {
      const rows = await fetchExportRows();
      const header = [
        'createdAt',
        'source',
        'userId',
        'userName',
        'apiKeyId',
        'apiKeyName',
        'workspaceId',
        'conversationId',
        'model',
        'promptTokens',
        'cachedTokens',
        'completionTokens',
        'reasoningTokens',
        'ttftMs',
        'decodeTps',
        'durationMs',
        'toolCalls',
        'toolErrors',
        'toolMs',
        'retries',
        'statusCode',
      ];
      const lines = [
        header.join(','),
        ...rows.map((r) =>
          [
            new Date(normalizeEpochMs(r.createdAt)).toISOString(),
            r.source ?? 'api',
            r.userId ?? '',
            r.userId ? userNameMap.get(r.userId) || r.userId : '',
            r.apiKeyId ?? '',
            r.apiKeyId ? keyNameMap.get(r.apiKeyId) || r.apiKeyId : '控制台',
            r.workspaceId ?? '',
            r.conversationId ?? '',
            r.model,
            safeNum(r.promptTokens),
            safeNum(r.cachedTokens),
            safeNum(r.completionTokens),
            safeNum(r.reasoningTokens),
            safeNum(r.ttftMs),
            safeNum(r.decodeTps),
            safeNum(r.durationMs),
            safeNum(r.toolCalls),
            safeNum(r.toolErrors),
            safeNum(r.toolMs),
            safeNum(r.retries),
            safeNum(r.statusCode),
          ]
            .map(csvCell)
            .join(','),
        ),
      ];
      downloadFile(
        `sm75-usage-${range}-${new Date().toISOString().slice(0, 10)}.csv`,
        `${lines.join('\n')}\n`,
        'text/csv;charset=utf-8',
      );
    } finally {
      setExporting(false);
    }
  };

  const handleExportJson = async () => {
    if (!data || exporting) return;
    setExporting(true);
    try {
      const rows = await fetchExportRows();
      const payload = {
        exportedAt: new Date().toISOString(),
        filters: {
          range,
          source,
          model: modelFilter || null,
          apiKeyId: apiKeyFilter || null,
          userId: isAdmin && userIdFilter ? userIdFilter : null,
          search: debouncedSearch || null,
        },
        kpis,
        byModel,
        bySource,
        byKey: data.byKey ?? [],
        byUser: data.byUser ?? [],
        dailyByModel,
        conversations,
        totalRecentCount,
        exportedRowCount: rows.length,
        rows,
      };
      downloadFile(
        `sm75-usage-${range}-${new Date().toISOString().slice(0, 10)}.json`,
        `${JSON.stringify(payload, null, 2)}\n`,
        'application/json;charset=utf-8',
      );
    } finally {
      setExporting(false);
    }
  };

  const toggleInsight = (key: InsightKey) => {
    setActiveInsight((prev) => (prev === key ? null : key));
  };

  const exportDisabled =
    !data || exporting || (kpis.totalRequests === 0 && recentRows.length === 0);

  return (
    <div className="usage-b8" data-testid="usage-view">
      {/* 1. Top Unified Filter Toolbar (Single Clean Bar) */}
      <div className="ub8-toolbar" data-testid="usage-filter-toolbar">
        <div className="ub8-toolbar-group ub8-toolbar-filters">
          {/* Time Range Pills (default 7d) */}
          <div className="ub8-pill-group" role="tablist" aria-label="时间范围">
            {RANGE_OPTIONS.map((opt) => (
              <button
                key={opt.key}
                type="button"
                role="tab"
                aria-selected={range === opt.key}
                className={`ub8-pill${range === opt.key ? ' active' : ''}`}
                data-testid={`usage-range-${opt.key}`}
                onClick={() => setRange(opt.key)}
              >
                {opt.label}
              </button>
            ))}
          </div>

          {/* Source Pills with Compact Count Badges */}
          <div className="ub8-pill-group" role="tablist" aria-label="调用来源">
            {SOURCE_OPTIONS.map((opt) => {
              const count = sourceCountsBaseline[opt.key];
              return (
                <button
                  key={opt.key}
                  type="button"
                  role="tab"
                  aria-selected={source === opt.key}
                  className={`ub8-pill${source === opt.key ? ' active' : ''}`}
                  data-testid={`usage-source-${opt.key}`}
                  onClick={() => setSource(opt.key)}
                >
                  <span>{opt.label}</span>
                  {count !== null && count !== undefined && (
                    <span className="ub8-pill-count">{fmtInt(count)}</span>
                  )}
                </button>
              );
            })}
          </div>

          {/* Model Select */}
          <select
            className="select ub8-select mono"
            aria-label="筛选模型"
            data-testid="usage-filter-model"
            value={modelFilter}
            onChange={(e) => setModelFilter(e.target.value)}
          >
            <option value="">全部模型</option>
            {modelOptions.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>

          {/* API Key Select */}
          <select
            className="select ub8-select mono"
            aria-label="筛选 API Key"
            data-testid="usage-filter-key"
            value={apiKeyFilter}
            onChange={(e) => setApiKeyFilter(e.target.value)}
          >
            <option value="">全部 API Key</option>
            {apiKeyOptions.map(([kid, label]) => (
              <option key={kid} value={kid}>
                {label}
              </option>
            ))}
          </select>

          {/* Admin User Select */}
          {isAdmin && (
            <select
              className="select ub8-select"
              aria-label="筛选用户"
              data-testid="usage-filter-user"
              value={userIdFilter}
              onChange={(e) => setUserIdFilter(e.target.value)}
            >
              <option value="">全部用户</option>
              {userOptions.map(([uid, label]) => (
                <option key={uid} value={uid}>
                  {label}
                </option>
              ))}
            </select>
          )}

          {/* Search Input */}
          <div className="ub8-search-wrap">
            <Search size={13} className="ub8-search-icon" />
            <input
              type="search"
              className="ub8-search-input"
              data-testid="usage-filter-search"
              placeholder="搜索模型 / 会话 / 密钥 / 用户…"
              aria-label="搜索使用记录"
              value={searchInput}
              onChange={(e) => setSearchInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  setDebouncedSearch(searchInput.trim());
                }
              }}
            />
            {searchInput && (
              <button
                type="button"
                className="ub8-search-clear"
                aria-label="清空搜索"
                onClick={() => {
                  setSearchInput('');
                  setDebouncedSearch('');
                }}
              >
                <X size={12} />
              </button>
            )}
          </div>

          {hasCustomFilter && (
            <button
              type="button"
              className="btn btn-xs"
              data-testid="usage-filter-reset"
              onClick={handleResetFilters}
              title="恢复默认筛选条件（近 7 天 · 全部来源）"
            >
              <RotateCcw size={12} />
              重置
            </button>
          )}
        </div>

        <div className="ub8-toolbar-group ub8-toolbar-actions">
          <button
            type="button"
            className="btn btn-xs"
            data-testid="usage-export-csv"
            disabled={exportDisabled}
            onClick={() => void handleExportCsv()}
          >
            <Download size={12} />
            CSV
          </button>
          <button
            type="button"
            className="btn btn-xs"
            data-testid="usage-export-json"
            disabled={exportDisabled}
            onClick={() => void handleExportJson()}
          >
            <Download size={12} />
            JSON
          </button>
          <button
            type="button"
            className="btn btn-xs"
            data-testid="usage-refresh-btn"
            disabled={loading}
            onClick={() => void load()}
          >
            <RefreshCw size={12} className={loading ? 'spin' : ''} />
            刷新
          </button>
        </div>
      </div>

      {/* 2. Hero KPI Strip (5 Rich Cards, v0.2.0 Parity + Multi-Source) */}
      <div className="ub8-kpi-strip" data-testid="usage-kpi-strip">
        {/* KPI 1: Total Token Consumption */}
        <div className="ub8-kpi-card" title={`精确总计 ${fmtInt(kpis.totalTokens)} Token`}>
          <div className="ub8-kpi-top">
            <span className="ub8-kpi-label">
              <Layers size={13} />
              总 Token 消耗
            </span>
            <span className="chip mono tnum">{fmtInt(kpis.totalRequests)} 请求</span>
          </div>
          <div className="ub8-kpi-hero">
            <span className="ub8-kpi-val ub8-kpi-val-lg">{fmtTokensZh(kpis.totalTokens)}</span>
            <span className="ub8-kpi-unit">Token</span>
          </div>
          <div
            className="ub8-kpi-sub"
            title={`输入 ${fmtInt(kpis.promptTokens)} / 输出 ${fmtInt(kpis.completionTokens)} / 思考 ${fmtInt(kpis.reasoningTokens)}`}
          >
            输入 <strong>{fmtTokensZh(kpis.promptTokens)}</strong> / 输出{' '}
            <strong>{fmtTokensZh(kpis.completionTokens)}</strong> / 思考{' '}
            <strong>{fmtTokensZh(kpis.reasoningTokens)}</strong>
          </div>
          <div className="ub8-micro-bar" aria-hidden="true">
            <div
              className="ub8-micro-seg"
              style={{ width: `${tokenMixPcts.prompt}%`, background: 'var(--ub8-c1)' }}
            />
            <div
              className="ub8-micro-seg"
              style={{ width: `${tokenMixPcts.answer}%`, background: 'var(--ub8-c2)' }}
            />
            <div
              className="ub8-micro-seg"
              style={{ width: `${tokenMixPcts.reasoning}%`, background: 'var(--ub8-c3)' }}
            />
          </div>
        </div>

        {/* KPI 2: Prefix Cache Hit Rate */}
        <div className="ub8-kpi-card">
          <div className="ub8-kpi-top">
            <span className="ub8-kpi-label">
              <Database size={13} />
              前缀缓存命中率
            </span>
            <span className={`ub8-grade-badge ${gradeInfo.cls}`}>{gradeInfo.label}</span>
          </div>
          <div className="ub8-kpi-hero">
            <span className="ub8-kpi-val ub8-kpi-val-lg">
              {kpis.promptTokens > 0 ? `${kpis.cacheHitRate.toFixed(1)}%` : '0.0%'}
            </span>
          </div>
          <div className="ub8-kpi-sub" title={`前缀缓存累计复用 ${fmtInt(kpis.cachedTokens)} Token`}>
            缓存节省 <strong>{fmtTokensZh(kpis.cachedTokens)}</strong> Token
          </div>
          <div className="ub8-micro-bar" aria-hidden="true">
            <div
              className="ub8-micro-seg"
              style={{
                width: `${kpis.promptTokens > 0 ? kpis.cacheHitRate : 0}%`,
                background: 'var(--ok)',
              }}
            />
          </div>
        </div>

        {/* KPI 3: Avg TTFT & Decode Rate */}
        <div className="ub8-kpi-card">
          <div className="ub8-kpi-top">
            <span className="ub8-kpi-label">
              <Gauge size={13} />
              平均首字延迟 & 生成速率
            </span>
          </div>
          <div className="ub8-kpi-hero">
            <span className="ub8-kpi-val ub8-kpi-val-lg">
              TTFT {kpis.avgTtftMs > 0 ? fmtDuration(kpis.avgTtftMs) : '—'}
            </span>
          </div>
          <div className="ub8-kpi-sub">
            均值 <strong>{kpis.avgDecodeTps > 0 ? kpis.avgDecodeTps.toFixed(1) : '0.0'} tok/s</strong>{' '}
            · 平均耗时{' '}
            <strong>{kpis.avgLatencyMs > 0 ? fmtDuration(kpis.avgLatencyMs) : '0ms'}</strong>
          </div>
          <div className="ub8-micro-bar" aria-hidden="true">
            <div
              className="ub8-micro-seg"
              style={{
                width: `${kpis.avgDecodeTps > 0 ? Math.min(100, Math.max(12, kpis.avgDecodeTps)) : 0}%`,
                background: 'var(--info)',
              }}
            />
          </div>
        </div>

        {/* KPI 4: Active Hours & Conversation Coverage */}
        <div className="ub8-kpi-card">
          <div className="ub8-kpi-top">
            <span className="ub8-kpi-label">
              <Clock size={13} />
              活跃时长与会话覆盖
            </span>
          </div>
          <div className="ub8-kpi-hero">
            <span className="ub8-kpi-val ub8-kpi-val-lg">活跃 {fmtHours(kpis.activeHours)}h</span>
          </div>
          <div className="ub8-kpi-sub">
            覆盖 <strong>{fmtInt(kpis.trackedConversations)}</strong> 个会话 ·{' '}
            <strong>{fmtInt(kpis.totalRequests)}</strong> 次请求
          </div>
          <div className="ub8-micro-bar" aria-hidden="true">
            {sourceStats.items.map((s) => (
              <div
                key={s.source}
                className="ub8-micro-seg"
                style={{
                  width: `${s.sharePct}%`,
                  background:
                    s.source === 'workbench'
                      ? 'var(--ub8-c1)'
                      : s.source === 'chat'
                        ? 'var(--ub8-c2)'
                        : 'var(--ub8-c3)',
                }}
              />
            ))}
          </div>
        </div>

        {/* KPI 5: Tool Calls & Stability */}
        <div className="ub8-kpi-card">
          <div className="ub8-kpi-top">
            <span className="ub8-kpi-label">
              <ShieldCheck size={13} />
              工具与稳定性
            </span>
            <span
              className={`chip tnum ${
                kpis.errorRequests > 0
                  ? 'chip-danger'
                  : kpis.retries > 0
                    ? 'chip-warn'
                    : 'chip-ok'
              }`}
            >
              成功率 {reliabilityPct.toFixed(1)}%
            </span>
          </div>
          <div className="ub8-kpi-hero">
            <span className="ub8-kpi-val">{fmtInt(kpis.toolCalls)} 次工具调用</span>
          </div>
          <div className="ub8-kpi-sub">
            <strong>{fmtInt(kpis.errorRequests)}</strong> 次报错 ·{' '}
            <strong>{fmtInt(kpis.retries)}</strong> 次重试
            {kpis.toolErrors > 0 ? ` · 工具异常 ${fmtInt(kpis.toolErrors)}` : ''}
          </div>
          <div className="ub8-micro-bar" aria-hidden="true">
            <div
              className="ub8-micro-seg"
              style={{
                width: `${kpis.totalRequests > 0 ? reliabilityPct : 0}%`,
                background: kpis.errorRequests > 0 ? 'var(--warn)' : 'var(--ok)',
              }}
            />
          </div>
        </div>
      </div>

      <div className="ub8-body">
        {/* 3. 6 Interactive Insight Leaderboard Cards + Click-to-Expand Drilldown */}
        <section className="ub8-insights-wrap" aria-label="对话开销与模型洞察风云榜">
          <div className="ub8-section-head">
            <div className="ub8-section-title-wrap">
              <h2 className="ub8-section-title">模型风云榜与全链路归因</h2>
              <span className="ub8-section-sub">
                点击任一洞察卡片即可展开深度透视排行（再次点击收起）
              </span>
            </div>
          </div>

          <div className="ub8-insights-grid" data-testid="usage-insights-grid">
            {/* Insight 1: Speed King (Fastest TTFT) */}
            <button
              type="button"
              className={`ub8-insight-card${activeInsight === 'speed' ? ' active' : ''}`}
              data-testid="usage-insight-speed"
              aria-expanded={activeInsight === 'speed'}
              onClick={() => toggleInsight('speed')}
            >
              <div className="ub8-insight-head">
                <span className="ub8-insight-tag tone-ok">
                  <Zap size={13} />
                  极致响应
                </span>
                <span className="ub8-insight-cat">速度王者（最快 TTFT）</span>
              </div>
              <div className="ub8-insight-main" title={fastKing?.model || '暂无测速数据'}>
                {fastKing ? fastKing.model : '暂无测速数据'}
              </div>
              <div className="ub8-insight-desc">首字响应最迅速，交互改错与实时补全利器</div>
              <div className="ub8-insight-metric tone-ok">
                {fastKing
                  ? `TTFT ${fmtDuration(fastKing.avgTtftMs > 0 ? fastKing.avgTtftMs : fastKing.avgLatencyMs)} · ${
                      fastKing.avgDecodeTps > 0
                        ? `${fastKing.avgDecodeTps.toFixed(1)} tok/s`
                        : `${fmtInt(fastKing.requests)} 次调用`
                    }`
                  : '等待首字延迟采样'}
              </div>
              <div className="ub8-insight-foot">
                <span>最快首字延迟</span>
                <span className="ub8-insight-cta">
                  {activeInsight === 'speed' ? '收起透视 ▴' : '透视详情 ›'}
                </span>
              </div>
            </button>

            {/* Insight 2: Latency Bottleneck (Slowest Response) */}
            <button
              type="button"
              className={`ub8-insight-card${activeInsight === 'latency' ? ' active' : ''}`}
              data-testid="usage-insight-latency"
              aria-expanded={activeInsight === 'latency'}
              onClick={() => toggleInsight('latency')}
            >
              <div className="ub8-insight-head">
                <span className="ub8-insight-tag tone-warn">
                  <Clock size={13} />
                  排队排查
                </span>
                <span className="ub8-insight-cat">延迟瓶颈（最慢响应）</span>
              </div>
              <div className="ub8-insight-main" title={slowKing?.model || '暂无耗时数据'}>
                {slowKing ? slowKing.model : '暂无耗时数据'}
              </div>
              <div className="ub8-insight-desc">端到端响应与首字等待最久，定位卡顿瓶颈</div>
              <div className="ub8-insight-metric tone-warn">
                {slowKing
                  ? `均耗时 ${fmtDuration(slowKing.avgLatencyMs)} · TTFT ${
                      slowKing.avgTtftMs > 0 ? fmtDuration(slowKing.avgTtftMs) : '—'
                    }`
                  : '等待请求耗时记录'}
              </div>
              <div className="ub8-insight-foot">
                <span>等待时长占比</span>
                <span className="ub8-insight-cta">
                  {activeInsight === 'latency' ? '收起透视 ▴' : '透视详情 ›'}
                </span>
              </div>
            </button>

            {/* Insight 3: Deep Thinking (Reasoning Ratio) */}
            <button
              type="button"
              className={`ub8-insight-card${activeInsight === 'thinking' ? ' active' : ''}`}
              data-testid="usage-insight-thinking"
              aria-expanded={activeInsight === 'thinking'}
              onClick={() => toggleInsight('thinking')}
            >
              <div className="ub8-insight-head">
                <span className="ub8-insight-tag tone-purple">
                  <Brain size={13} />
                  推理硬核
                </span>
                <span className="ub8-insight-cat">推理占比（思考推导）</span>
              </div>
              <div className="ub8-insight-main" title={thinkKing?.model || '暂无思考记录'}>
                {thinkKing ? thinkKing.model : '暂无思考记录'}
              </div>
              <div className="ub8-insight-desc">思考推导 Token 占自身输出总量的比重最高</div>
              <div className="ub8-insight-metric tone-purple">
                {thinkKing
                  ? `思考占比 ${thinkKing.reasoningRatio.toFixed(1)}% · ${fmtTokensZh(thinkKing.reasoningTokens)} Token`
                  : '当前无推理 Token 消耗'}
              </div>
              <div className="ub8-insight-foot">
                <span>思考 vs 正文输出</span>
                <span className="ub8-insight-cta">
                  {activeInsight === 'thinking' ? '收起透视 ▴' : '透视详情 ›'}
                </span>
              </div>
            </button>

            {/* Insight 4: Cache Master (Highest Reuse) */}
            <button
              type="button"
              className={`ub8-insight-card${activeInsight === 'cache' ? ' active' : ''}`}
              data-testid="usage-insight-cache"
              aria-expanded={activeInsight === 'cache'}
              onClick={() => toggleInsight('cache')}
            >
              <div className="ub8-insight-head">
                <span
                  className={`ub8-insight-tag ${
                    (cacheKing?.cacheHitRate ?? 0) >= 45 ? 'tone-ok' : 'tone-warn'
                  }`}
                >
                  <Database size={13} />
                  {(cacheKing?.cacheHitRate ?? 0) >= 45 ? '省流标杆' : '复用待提升'}
                </span>
                <span className="ub8-insight-cat">缓存能手（最高复用）</span>
              </div>
              <div className="ub8-insight-main" title={cacheKing?.model || '暂无输入记录'}>
                {cacheKing ? cacheKing.model : '暂无输入记录'}
              </div>
              <div className="ub8-insight-desc">
                {(cacheKing?.cacheHitRate ?? 0) >= 45
                  ? '前缀缓存复用率高，显著降低长上下文预填充开销'
                  : '长上下文新增输入偏多，可开启前缀缓存提升复用'}
              </div>
              <div
                className={`ub8-insight-metric ${
                  (cacheKing?.cacheHitRate ?? 0) >= 45 ? 'tone-ok' : 'tone-warn'
                }`}
              >
                {cacheKing
                  ? `命中 ${cacheKing.cacheHitRate.toFixed(1)}% · 复用 ${fmtTokensZh(cacheKing.cachedTokens)} Token`
                  : '等待输入缓存样本'}
              </div>
              <div className="ub8-insight-foot">
                <span>复用 vs 新增输入</span>
                <span className="ub8-insight-cta">
                  {activeInsight === 'cache' ? '收起透视 ▴' : '透视详情 ›'}
                </span>
              </div>
            </button>

            {/* Insight 5: Tools & Workbench Attribution */}
            <button
              type="button"
              className={`ub8-insight-card${activeInsight === 'tools' ? ' active' : ''}`}
              data-testid="usage-insight-tools"
              aria-expanded={activeInsight === 'tools'}
              onClick={() => toggleInsight('tools')}
            >
              <div className="ub8-insight-head">
                <span className="ub8-insight-tag tone-accent">
                  <Wrench size={13} />
                  全端归因
                </span>
                <span className="ub8-insight-cat">工具与工作台归因</span>
              </div>
              <div className="ub8-insight-main">
                {kpis.toolCalls > 0
                  ? `工具 ${fmtInt(kpis.toolCalls)} 次 · 耗时 ${fmtDuration(kpis.totalToolMs)}`
                  : `工作台 ${fmtInt(sourceStats.items[0].requests)} · 直连 ${fmtInt(sourceStats.items[1].requests)} · API ${fmtInt(sourceStats.items[2].requests)}`}
              </div>
              <div className="ub8-insight-desc">
                智能体工作台、直连对话与外部 API 流量及工具耗时拆解
              </div>
              <div className="ub8-insight-metric tone-accent">
                工作台 {sourceStats.items[0].sharePct.toFixed(0)}% · 直连{' '}
                {sourceStats.items[1].sharePct.toFixed(0)}% · API{' '}
                {sourceStats.items[2].sharePct.toFixed(0)}%
              </div>
              <div className="ub8-insight-foot">
                <span>来源与重度工具会话</span>
                <span className="ub8-insight-cta">
                  {activeInsight === 'tools' ? '收起透视 ▴' : '透视详情 ›'}
                </span>
              </div>
            </button>

            {/* Insight 6: Operational Reliability (Fault Triage) */}
            <button
              type="button"
              className={`ub8-insight-card${activeInsight === 'reliability' ? ' active' : ''}`}
              data-testid="usage-insight-reliability"
              aria-expanded={activeInsight === 'reliability'}
              onClick={() => toggleInsight('reliability')}
            >
              <div className="ub8-insight-head">
                <span
                  className={`ub8-insight-tag ${
                    kpis.errorRequests + kpis.toolErrors > 0
                      ? 'tone-danger'
                      : kpis.retries > 0
                        ? 'tone-warn'
                        : 'tone-ok'
                  }`}
                >
                  <Activity size={13} />
                  {kpis.errorRequests + kpis.toolErrors > 0
                    ? '异常分诊'
                    : kpis.retries > 0
                      ? '存在重试'
                      : '稳健运行'}
                </span>
                <span className="ub8-insight-cat">运行可靠度（故障排查）</span>
              </div>
              <div className="ub8-insight-main">
                {kpis.totalRequests > 0 ? `${reliabilityPct.toFixed(1)}% 整体可靠度` : '100% 待命就绪'}
              </div>
              <div className="ub8-insight-desc">
                {kpis.errorRequests + kpis.toolErrors + kpis.retries > 0
                  ? '存在请求异常、工具非零退出或重试，点击定位故障源'
                  : '未发生 HTTP 报错、工具失败或重试异常'}
              </div>
              <div
                className={`ub8-insight-metric ${
                  kpis.errorRequests + kpis.toolErrors > 0
                    ? 'tone-danger'
                    : kpis.retries > 0
                      ? 'tone-warn'
                      : 'tone-ok'
                }`}
              >
                {fmtInt(kpis.errorRequests)} 请求报错 · {fmtInt(kpis.toolErrors)} 工具异常 ·{' '}
                {fmtInt(kpis.retries)} 重试
              </div>
              <div className="ub8-insight-foot">
                <span>故障权重排查</span>
                <span className="ub8-insight-cta">
                  {activeInsight === 'reliability' ? '收起透视 ▴' : '透视详情 ›'}
                </span>
              </div>
            </button>
          </div>

          {/* Shared Expandable Drilldown Panel */}
          {activeInsight && (
            <div className="ub8-drilldown" data-testid="usage-insight-drilldown">
              <div className="ub8-drilldown-head">
                <div className="ub8-drilldown-titles">
                  <span className="ub8-drilldown-title">
                    {activeInsight === 'speed' && '速度王者 · 模型首字响应延迟对比 (TTFT)'}
                    {activeInsight === 'latency' && '延迟瓶颈 · 模型响应耗时与总等待份额排行'}
                    {activeInsight === 'thinking' && '思考推导 · 模型推理与正文输出算力拆解'}
                    {activeInsight === 'cache' && '缓存能手 · 模型前缀缓存复用 vs 新增输入对比'}
                    {activeInsight === 'tools' && '工具与工作台归因 · 三端渠道开销与高耗时工具会话'}
                    {activeInsight === 'reliability' && '运行可靠度 · 故障会话与异常模型快速分诊'}
                  </span>
                  <span className="ub8-drilldown-sub">
                    {activeInsight === 'speed' &&
                      '按平均首字延迟 (TTFT) 升序排列，最快模型敏捷度记 100 分'}
                    {activeInsight === 'latency' &&
                      '按平均端到端耗时降序排列，量化各模型占全局累计等待时间的份额'}
                    {activeInsight === 'thinking' &&
                      '按思考 Token 占输出比例降序排列（紫色：思考推导 / 蓝色：正文回答）'}
                    {activeInsight === 'cache' &&
                      '按前缀缓存命中率降序排列（绿色：缓存命中复用 / 灰色：未命中新输入）'}
                    {activeInsight === 'tools' &&
                      '汇总智能体工作台、直连对话与外部 API 占比，并按工具耗时降序定位重度会话'}
                    {activeInsight === 'reliability' &&
                      '按综合故障权重（工具报错×100 + 重试 + 请求报错）降序分诊'}
                  </span>
                </div>
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() => setActiveInsight(null)}
                >
                  收起 ✕
                </button>
              </div>

              {/* Drilldown 1: Speed */}
              {activeInsight === 'speed' && (
                <div className="ub8-rank-list">
                  {speedModels.length === 0 ? (
                    <div className="ub8-empty-box">当前筛选条件下暂无首字响应延迟采样数据。</div>
                  ) : (
                    speedModels.map((m, idx) => {
                      const metricMs = m.avgTtftMs > 0 ? m.avgTtftMs : m.avgLatencyMs;
                      const bestMs =
                        speedModels[0].avgTtftMs > 0
                          ? speedModels[0].avgTtftMs
                          : speedModels[0].avgLatencyMs;
                      const agility =
                        metricMs > 0
                          ? Math.max(8, Math.min(100, Math.round((bestMs / metricMs) * 100)))
                          : 0;
                      const barColor =
                        metricMs < 1000
                          ? 'var(--ok)'
                          : metricMs < 3000
                            ? 'var(--accent)'
                            : 'var(--warn)';
                      return (
                        <div key={m.model} className="ub8-rank-item">
                          <div className="ub8-rank-top">
                            <div className="ub8-rank-left">
                              <span className={`ub8-rank-badge${idx === 0 ? ' gold' : ''}`}>
                                #{idx + 1}
                              </span>
                              <span className="ub8-rank-name mono" title={m.model}>
                                {m.model}
                              </span>
                            </div>
                            <span className="ub8-rank-val mono" style={{ color: barColor }}>
                              TTFT {m.avgTtftMs > 0 ? fmtDuration(m.avgTtftMs) : fmtDuration(metricMs)}
                            </span>
                          </div>
                          <div className="ub8-bar-track">
                            <div
                              className="ub8-bar-fill"
                              style={{ width: `${agility}%`, background: barColor }}
                            />
                          </div>
                          <div className="ub8-rank-meta">
                            <span>
                              敏捷得分 <strong>{agility} 分</strong> · 生成速率{' '}
                              <strong>
                                {m.avgDecodeTps > 0 ? `${m.avgDecodeTps.toFixed(1)} tok/s` : '—'}
                              </strong>
                            </span>
                            <span>
                              平均总耗时 <strong>{fmtDuration(m.avgLatencyMs)}</strong> · 调用{' '}
                              <strong>{fmtInt(m.requests)}</strong> 次
                            </span>
                          </div>
                        </div>
                      );
                    })
                  )}
                </div>
              )}

              {/* Drilldown 2: Latency */}
              {activeInsight === 'latency' && (
                <div className="ub8-rank-list">
                  {latencyModels.length === 0 ? (
                    <div className="ub8-empty-box">当前筛选条件下暂无响应耗时采样数据。</div>
                  ) : (
                    latencyModels.map((m, idx) => {
                      const maxLat = Math.max(1, latencyModels[0].avgLatencyMs);
                      const barPct = Math.max(
                        8,
                        Math.min(100, Math.round((m.avgLatencyMs / maxLat) * 100)),
                      );
                      const modelWait = safeNum(m.avgLatencyMs) * safeNum(m.requests);
                      const waitShare =
                        totalModelWaitMs > 0 ? clampPct((modelWait / totalModelWaitMs) * 100) : 0;
                      const barColor =
                        m.avgLatencyMs >= 8000
                          ? 'var(--danger)'
                          : m.avgLatencyMs >= 2500
                            ? 'var(--warn)'
                            : 'var(--accent)';
                      return (
                        <div key={m.model} className="ub8-rank-item">
                          <div className="ub8-rank-top">
                            <div className="ub8-rank-left">
                              <span className={`ub8-rank-badge${idx === 0 ? ' gold' : ''}`}>
                                #{idx + 1}
                              </span>
                              <span className="ub8-rank-name mono" title={m.model}>
                                {m.model}
                              </span>
                            </div>
                            <span className="ub8-rank-val mono" style={{ color: barColor }}>
                              均耗时 {fmtDuration(m.avgLatencyMs)}
                            </span>
                          </div>
                          <div className="ub8-bar-track">
                            <div
                              className="ub8-bar-fill"
                              style={{ width: `${barPct}%`, background: barColor }}
                            />
                          </div>
                          <div className="ub8-rank-meta">
                            <span>
                              占全局等待总时长 <strong>{waitShare.toFixed(1)}%</strong>（累计{' '}
                              {fmtDuration(modelWait)}）
                            </span>
                            <span>
                              首字延迟 <strong>{m.avgTtftMs > 0 ? fmtDuration(m.avgTtftMs) : '—'}</strong>{' '}
                              · 调用 <strong>{fmtInt(m.requests)}</strong> 次
                            </span>
                          </div>
                        </div>
                      );
                    })
                  )}
                </div>
              )}

              {/* Drilldown 3: Thinking */}
              {activeInsight === 'thinking' && (
                <div className="ub8-rank-list">
                  {thinkingModels.length === 0 ? (
                    <div className="ub8-empty-box">当前筛选条件下暂无模型输出记录。</div>
                  ) : (
                    thinkingModels.map((m, idx) => {
                      const comp = Math.max(0, safeNum(m.completionTokens));
                      const reas = Math.min(comp > 0 ? comp : safeNum(m.reasoningTokens), safeNum(m.reasoningTokens));
                      const ans = Math.max(0, comp - reas);
                      const denom = Math.max(1, reas + ans);
                      const thinkPct = clampPct((reas / denom) * 100);
                      const ansPct = Math.max(0, 100 - thinkPct);
                      return (
                        <div key={m.model} className="ub8-rank-item">
                          <div className="ub8-rank-top">
                            <div className="ub8-rank-left">
                              <span className={`ub8-rank-badge${idx === 0 ? ' gold' : ''}`}>
                                #{idx + 1}
                              </span>
                              <span className="ub8-rank-name mono" title={m.model}>
                                {m.model}
                              </span>
                            </div>
                            <span
                              className="ub8-rank-val mono"
                              style={{ color: 'var(--chart-purple)' }}
                            >
                              思考占比 {m.reasoningRatio.toFixed(1)}%
                            </span>
                          </div>
                          <div className="ub8-bar-track">
                            <div
                              className="ub8-bar-fill"
                              style={{ width: `${thinkPct}%`, background: 'var(--ub8-c3)' }}
                              title={`思考推导: ${fmtInt(reas)} Token (${thinkPct.toFixed(1)}%)`}
                            />
                            <div
                              className="ub8-bar-fill"
                              style={{ width: `${ansPct}%`, background: 'var(--ub8-c1)' }}
                              title={`正文回答: ${fmtInt(ans)} Token (${ansPct.toFixed(1)}%)`}
                            />
                          </div>
                          <div className="ub8-rank-meta">
                            <span>
                              思考推导 <strong>{fmtTokensZh(reas)}</strong> Token (
                              {thinkPct.toFixed(1)}%)
                            </span>
                            <span>
                              正文输出 <strong>{fmtTokensZh(ans)}</strong> Token · 共{' '}
                              <strong>{fmtInt(m.requests)}</strong> 次请求
                            </span>
                          </div>
                        </div>
                      );
                    })
                  )}
                </div>
              )}

              {/* Drilldown 4: Cache */}
              {activeInsight === 'cache' && (
                <div className="ub8-rank-list">
                  {cacheModels.length === 0 ? (
                    <div className="ub8-empty-box">当前筛选条件下暂无输入与前缀缓存记录。</div>
                  ) : (
                    cacheModels.map((m, idx) => {
                      const prompt = Math.max(0, safeNum(m.promptTokens));
                      const cached = Math.min(prompt, Math.max(0, safeNum(m.cachedTokens)));
                      const fresh = Math.max(0, prompt - cached);
                      const hitPct = clampPct(m.cacheHitRate);
                      return (
                        <div key={m.model} className="ub8-rank-item">
                          <div className="ub8-rank-top">
                            <div className="ub8-rank-left">
                              <span className={`ub8-rank-badge${idx === 0 ? ' gold' : ''}`}>
                                #{idx + 1}
                              </span>
                              <span className="ub8-rank-name mono" title={m.model}>
                                {m.model}
                              </span>
                            </div>
                            <span className="ub8-rank-val mono" style={{ color: 'var(--ok)' }}>
                              命中率 {hitPct.toFixed(1)}%
                            </span>
                          </div>
                          <div className="ub8-bar-track">
                            <div
                              className="ub8-bar-fill"
                              style={{ width: `${hitPct}%`, background: 'var(--ok)' }}
                              title={`命中复用: ${fmtInt(cached)} Token`}
                            />
                            <div
                              className="ub8-bar-fill"
                              style={{ width: `${Math.max(0, 100 - hitPct)}%`, background: 'var(--ub8-c5)' }}
                              title={`新增输入: ${fmtInt(fresh)} Token`}
                            />
                          </div>
                          <div className="ub8-rank-meta">
                            <span>
                              缓存复用 <strong>{fmtTokensZh(cached)}</strong> Token (
                              {hitPct.toFixed(1)}%)
                            </span>
                            <span>
                              新增输入 <strong>{fmtTokensZh(fresh)}</strong> Token · 总输入{' '}
                              <strong>{fmtTokensZh(prompt)}</strong>
                            </span>
                          </div>
                        </div>
                      );
                    })
                  )}
                </div>
              )}

              {/* Drilldown 5: Tools & Multi-Source Attribution */}
              {activeInsight === 'tools' && (
                <div className="ub8-rank-list">
                  <div className="ub8-bar-track" style={{ height: 9 }}>
                    {sourceStats.items.map((s) => (
                      <div
                        key={s.source}
                        className="ub8-bar-fill"
                        style={{
                          width: `${s.sharePct}%`,
                          background:
                            s.source === 'workbench'
                              ? 'var(--ub8-c1)'
                              : s.source === 'chat'
                                ? 'var(--ub8-c2)'
                                : 'var(--ub8-c3)',
                        }}
                        title={`${s.label}: ${fmtTokensZh(s.totalTokens)} Token (${s.sharePct.toFixed(1)}%)`}
                      />
                    ))}
                  </div>

                  <div className="ub8-source-cards">
                    {sourceStats.items.map((s) => (
                      <div key={s.source} className="ub8-source-card">
                        <div className="ub8-source-card-head">
                          <span className={`ub8-src-tag ${s.source}`}>{s.label}</span>
                          <span className="mono">{s.sharePct.toFixed(1)}%</span>
                        </div>
                        <div className="ub8-source-card-val">
                          {fmtTokensZh(s.totalTokens)}{' '}
                          <span className="ub8-kpi-unit">Token</span>
                        </div>
                        <div className="ub8-source-card-sub">
                          {fmtInt(s.requests)} 次请求 · 缓存命中 {s.hitPct.toFixed(1)}% · TTFT{' '}
                          {s.avgTtftMs > 0 ? fmtDuration(s.avgTtftMs) : '—'}
                        </div>
                      </div>
                    ))}
                  </div>

                  {topToolConversations.length > 0 ? (
                    <>
                      <div
                        style={{
                          fontSize: 'var(--text-xs)',
                          fontWeight: 600,
                          color: 'var(--text-secondary)',
                          marginTop: 4,
                        }}
                      >
                        重度工具耗时会话 TOP {topToolConversations.length}（模型推理 vs 本地工具执行）
                      </div>
                      {topToolConversations.map((c, idx) => {
                        const totMs = Math.max(1, safeNum(c.modelMs) + safeNum(c.toolMs));
                        const toolPct = clampPct((safeNum(c.toolMs) / totMs) * 100);
                        const modelPct = Math.max(0, 100 - toolPct);
                        return (
                          <div
                            key={`${c.id}-${c.source}-${c.model}`}
                            className="ub8-rank-item"
                          >
                            <div className="ub8-rank-top">
                              <div className="ub8-rank-left">
                                <span className={`ub8-rank-badge${idx === 0 ? ' gold' : ''}`}>
                                  #{idx + 1}
                                </span>
                                <span className={`ub8-src-tag ${sourceCssClass(c.source)}`}>
                                  {sourceShortLabel(c.source)}
                                </span>
                                <span className="ub8-rank-name" title={c.title}>
                                  {c.title}
                                </span>
                              </div>
                              <span className="ub8-rank-val mono">
                                工具 {fmtDuration(c.toolMs)} ({fmtInt(c.toolCalls)} 次)
                              </span>
                            </div>
                            <div className="ub8-bar-track">
                              <div
                                className="ub8-bar-fill"
                                style={{ width: `${modelPct}%`, background: 'var(--ub8-c1)' }}
                                title={`模型耗时: ${fmtDuration(c.modelMs)}`}
                              />
                              <div
                                className="ub8-bar-fill"
                                style={{ width: `${toolPct}%`, background: 'var(--ub8-c2)' }}
                                title={`工具耗时: ${fmtDuration(c.toolMs)}`}
                              />
                            </div>
                            <div className="ub8-rank-meta">
                              <span>
                                模型推理 <strong>{fmtDuration(c.modelMs)}</strong> (
                                {modelPct.toFixed(0)}%) · 工具执行{' '}
                                <strong>{fmtDuration(c.toolMs)}</strong> ({toolPct.toFixed(0)}%)
                              </span>
                              <span className="mono">{c.model}</span>
                            </div>
                          </div>
                        );
                      })}
                    </>
                  ) : (
                    <div className="ub8-rank-meta" style={{ paddingTop: 2 }}>
                      <span>
                        累计工具调用 <strong>{fmtInt(kpis.toolCalls)}</strong> 次 · 工具总耗时{' '}
                        <strong>{fmtDuration(kpis.totalToolMs)}</strong>（当前会话列表无独立工具耗时记录）
                      </span>
                    </div>
                  )}
                </div>
              )}

              {/* Drilldown 6: Reliability Triage */}
              {activeInsight === 'reliability' && (
                <div className="ub8-rank-list">
                  {triageConversations.length === 0 &&
                  triageModels.length === 0 &&
                  kpis.errorRequests === 0 &&
                  kpis.toolErrors === 0 &&
                  kpis.retries === 0 ? (
                    <div className="ub8-all-clear">
                      ✓ 当前筛选范围内全部请求与工具执行 100% 顺畅，零 HTTP 异常、零工具报错、零重试！
                    </div>
                  ) : (
                    <>
                      {triageConversations.map((c, idx) => (
                        <div
                          key={`conv-${c.id}-${c.source}-${c.model}`}
                          className="ub8-rank-item"
                        >
                          <div className="ub8-rank-top">
                            <div className="ub8-rank-left">
                              <span className={`ub8-rank-badge${idx === 0 ? ' gold' : ''}`}>
                                #{idx + 1}
                              </span>
                              <span className={`ub8-src-tag ${sourceCssClass(c.source)}`}>
                                {sourceShortLabel(c.source)}
                              </span>
                              <span className="ub8-rank-name" title={c.title}>
                                {c.title}
                              </span>
                            </div>
                            <span
                              className="ub8-rank-val mono"
                              style={{
                                color: c.toolErrors > 0 ? 'var(--danger)' : 'var(--warn)',
                              }}
                            >
                              {c.toolErrors > 0 ? `${fmtInt(c.toolErrors)} 工具报错 · ` : ''}
                              {fmtInt(c.retries)} 次重试
                            </span>
                          </div>
                          <div className="ub8-rank-meta">
                            <span>
                              主用模型 <strong className="mono">{c.model}</strong> · 故障权重{' '}
                              <strong>{c.faultScore}</strong>
                            </span>
                            <span>
                              请求 <strong>{fmtInt(c.requests)}</strong> 次 · 消耗{' '}
                              <strong>{fmtTokensZh(c.totalTokens)}</strong> Token
                            </span>
                          </div>
                        </div>
                      ))}

                      {triageModels.map((m, idx) => (
                        <div key={`mdl-${m.model}`} className="ub8-rank-item">
                          <div className="ub8-rank-top">
                            <div className="ub8-rank-left">
                              <span
                                className={`ub8-rank-badge${
                                  triageConversations.length === 0 && idx === 0 ? ' gold' : ''
                                }`}
                              >
                                模型
                              </span>
                              <span className="ub8-rank-name mono" title={m.model}>
                                {m.model}
                              </span>
                            </div>
                            <span
                              className="ub8-rank-val mono"
                              style={{
                                color:
                                  m.errorRequests + m.toolErrors > 0
                                    ? 'var(--danger)'
                                    : 'var(--warn)',
                              }}
                            >
                              {fmtInt(m.errorRequests)} 请求异常 · {fmtInt(m.toolErrors)} 工具报错 ·{' '}
                              {fmtInt(m.retries)} 重试
                            </span>
                          </div>
                          <div className="ub8-rank-meta">
                            <span>
                              综合故障分 <strong>{m.faultScore}</strong> · 模型成功率{' '}
                              <strong>
                                {m.requests > 0
                                  ? `${(
                                      ((m.requests - Math.min(m.requests, m.errorRequests)) /
                                        m.requests) *
                                      100
                                    ).toFixed(1)}%`
                                  : '100.0%'}
                              </strong>
                            </span>
                            <span>
                              总请求 <strong>{fmtInt(m.requests)}</strong> 次 · 平均耗时{' '}
                              <strong>{fmtDuration(m.avgLatencyMs)}</strong>
                            </span>
                          </div>
                        </div>
                      ))}
                    </>
                  )}
                </div>
              )}
            </div>
          )}
        </section>

        {/* 4. Visual Analytics Row (2-Column Balanced Grid: Donut + Daily Stacked Bars) */}
        <section className="ub8-viz-grid" aria-label="模型份额与每日趋势">
          {/* Left: Interactive SVG Model Share Donut */}
          <div className="ub8-panel" data-testid="usage-model-donut">
            <div className="ub8-panel-head">
              <div className="ub8-panel-title-group">
                <span className="ub8-panel-title">模型 Token 份额分布</span>
                <span className="ub8-panel-sub">
                  Top 4 主力模型与长尾汇总（悬停环图或图例联动检视）
                </span>
              </div>
              <span className="chip mono tnum">{byModel.length} 款模型</span>
            </div>

            {donutSegments.length === 0 ? (
              <div className="ub8-empty-box">当前筛选条件下暂无模型调用分布。</div>
            ) : (
              <>
                <div className="ub8-donut-layout">
                  <div className="ub8-donut-box">
                    <svg
                      viewBox="0 0 120 120"
                      className="ub8-donut-svg"
                      role="img"
                      aria-label="模型 Token 消耗占比环形图"
                    >
                      <circle
                        cx="60"
                        cy="60"
                        r="44"
                        fill="none"
                        stroke="var(--ub8-track)"
                        strokeWidth="14"
                      />
                      <g transform="rotate(-90 60 60)">
                        {donutSegments.length === 1 ? (
                          <circle
                            cx="60"
                            cy="60"
                            r="44"
                            fill="none"
                            stroke={donutSegments[0].color}
                            strokeWidth={hoveredDonutIdx === 0 ? 16 : 14}
                            className="ub8-donut-seg"
                            onMouseEnter={() => setHoveredDonutIdx(0)}
                            onMouseLeave={() => setHoveredDonutIdx(null)}
                          />
                        ) : (
                          donutSegments.map((seg, idx) => {
                            const isHovered = hoveredDonutIdx === idx;
                            const isDimmed = hoveredDonutIdx !== null && !isHovered;
                            return (
                              <circle
                                key={seg.model}
                                cx="60"
                                cy="60"
                                r="44"
                                fill="none"
                                stroke={seg.color}
                                strokeWidth={isHovered ? 16.5 : 14}
                                strokeDasharray={seg.dasharray}
                                strokeDashoffset={seg.dashoffset}
                                opacity={isDimmed ? 0.45 : 1}
                                className="ub8-donut-seg"
                                onMouseEnter={() => setHoveredDonutIdx(idx)}
                                onMouseLeave={() => setHoveredDonutIdx(null)}
                              >
                                <title>{`${seg.model}: ${fmtTokensZh(seg.totalTokens)} Token (${seg.pct.toFixed(1)}%)`}</title>
                              </circle>
                            );
                          })
                        )}
                      </g>
                    </svg>
                    <div className="ub8-donut-center">
                      <span className="ub8-donut-pct">
                        {highlightDonutSeg ? `${highlightDonutSeg.pct.toFixed(1)}%` : '0%'}
                      </span>
                      <span className="ub8-donut-caption">
                        {activeDonutSeg ? '当前悬停' : '主力占比'}
                      </span>
                    </div>
                  </div>

                  <div className="ub8-donut-legend">
                    {donutSegments.map((seg, idx) => (
                      <button
                        key={seg.model}
                        type="button"
                        className={`ub8-legend-row${hoveredDonutIdx === idx ? ' active' : ''}`}
                        onMouseEnter={() => setHoveredDonutIdx(idx)}
                        onMouseLeave={() => setHoveredDonutIdx(null)}
                        onFocus={() => setHoveredDonutIdx(idx)}
                        onBlur={() => setHoveredDonutIdx(null)}
                        onClick={() => {
                          if (!seg.isOther) {
                            setModelFilter((cur) => (cur === seg.model ? '' : seg.model));
                          }
                        }}
                        title={
                          seg.isOther
                            ? `${seg.model}：${fmtInt(seg.totalTokens)} Token`
                            : `点击按模型筛选：${seg.model}`
                        }
                      >
                        <span className="ub8-legend-left">
                          <span className="ub8-swatch" style={{ background: seg.color }} />
                          <span className="ub8-legend-name mono">{seg.model}</span>
                        </span>
                        <span className="ub8-legend-right">
                          {fmtTokensZh(seg.totalTokens)} · {seg.pct.toFixed(1)}%
                        </span>
                      </button>
                    ))}
                  </div>
                </div>

                {highlightDonutSeg && (
                  <div className="ub8-donut-highlight">
                    <div className="ub8-donut-hl-left">
                      <span
                        className="ub8-swatch"
                        style={{ background: highlightDonutSeg.color }}
                      />
                      <span className="ub8-donut-hl-name mono" title={highlightDonutSeg.model}>
                        {highlightDonutSeg.model}
                      </span>
                      <span className="chip chip-accent">
                        {activeDonutSeg ? '当前高亮' : '全场主力'}
                      </span>
                    </div>
                    <div className="ub8-donut-hl-stats">
                      <span>
                        消耗 <strong>{fmtTokensZh(highlightDonutSeg.totalTokens)}</strong> Token
                      </span>
                      <span>
                        请求 <strong>{fmtInt(highlightDonutSeg.requests)}</strong> 次
                      </span>
                      <span>
                        均速{' '}
                        <strong>
                          {highlightDonutSeg.avgDecodeTps > 0
                            ? `${highlightDonutSeg.avgDecodeTps.toFixed(1)} tok/s`
                            : '—'}
                        </strong>
                      </span>
                    </div>
                  </div>
                )}
              </>
            )}
          </div>

          {/* Right: Daily Activity Stacked Bar Chart */}
          <div className="ub8-panel" data-testid="usage-daily-chart">
            <div className="ub8-panel-head">
              <div className="ub8-panel-title-group">
                <span className="ub8-panel-title">每日活跃度与 Token 趋势</span>
                <span className="ub8-panel-sub">
                  {dailyMode === 'model'
                    ? '柱体分色与左侧模型环图一致，悬停查看单日各模型明细'
                    : '按缓存复用输入、新增输入与模型输出三层堆叠'}
                </span>
              </div>
              <div className="ub8-pill-group" role="tablist" aria-label="每日趋势分色模式">
                <button
                  type="button"
                  role="tab"
                  aria-selected={dailyMode === 'model'}
                  className={`ub8-pill${dailyMode === 'model' ? ' active' : ''}`}
                  data-testid="usage-daily-mode-model"
                  onClick={() => setDailyMode('model')}
                >
                  按模型分色
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={dailyMode === 'io'}
                  className={`ub8-pill${dailyMode === 'io' ? ' active' : ''}`}
                  data-testid="usage-daily-mode-io"
                  onClick={() => setDailyMode('io')}
                >
                  输入 / 输出 / 缓存
                </button>
              </div>
            </div>

            {dailySeries.every((d) => d.totalTokens === 0 && d.requests === 0) ? (
              <div className="ub8-empty-box">当前时间范围内暂无按日活跃趋势数据。</div>
            ) : (
              <div className="ub8-daily-stage">
                {hoveredDay && (
                  <div
                    className={`ub8-tooltip ${
                      (hoveredDayIdx ?? 0) > dailySeries.length / 2 ? 'pos-left' : 'pos-right'
                    }`}
                  >
                    <div className="ub8-tooltip-head">
                      <span>
                        {hoveredDay.date}
                        {hoveredDay.label === '今天' || hoveredDay.label === '昨天'
                          ? ` (${hoveredDay.label})`
                          : ''}
                      </span>
                      <span className="mono">{fmtInt(hoveredDay.requests)} 请求</span>
                    </div>
                    <div className="ub8-tooltip-row">
                      <span>当日总消耗</span>
                      <strong>{fmtTokensZh(hoveredDay.totalTokens)} Token</strong>
                    </div>
                    {dailyMode === 'model' ? (
                      hoveredDay.modelSegments.length > 0 ? (
                        hoveredDay.modelSegments.map((seg) => (
                          <div key={seg.model} className="ub8-tooltip-row">
                            <span
                              style={{
                                display: 'inline-flex',
                                alignItems: 'center',
                                gap: 5,
                                minWidth: 0,
                                overflow: 'hidden',
                              }}
                            >
                              <span className="ub8-swatch" style={{ background: seg.color }} />
                              <span className="ellipsis mono">{seg.model}</span>
                            </span>
                            <strong>{fmtTokensZh(seg.tokens)}</strong>
                          </div>
                        ))
                      ) : (
                        <div className="ub8-tooltip-row">
                          <span>无模型 Token 消耗</span>
                          <strong>0</strong>
                        </div>
                      )
                    ) : (
                      <>
                        <div className="ub8-tooltip-row">
                          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                            <span className="ub8-swatch" style={{ background: 'var(--ub8-c1)' }} />
                            新增输入
                          </span>
                          <strong>
                            {fmtTokensZh(
                              Math.max(0, hoveredDay.promptTokens - hoveredDay.cachedTokens),
                            )}
                          </strong>
                        </div>
                        <div className="ub8-tooltip-row">
                          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                            <span className="ub8-swatch" style={{ background: 'var(--ok)' }} />
                            缓存复用
                          </span>
                          <strong>{fmtTokensZh(hoveredDay.cachedTokens)}</strong>
                        </div>
                        <div className="ub8-tooltip-row">
                          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                            <span className="ub8-swatch" style={{ background: 'var(--ub8-c3)' }} />
                            模型输出
                          </span>
                          <strong>{fmtTokensZh(hoveredDay.completionTokens)}</strong>
                        </div>
                      </>
                    )}
                  </div>
                )}

                <div className="ub8-daily-chart-area">
                  <div className="ub8-y-axis" aria-hidden="true">
                    <span>{fmtTokensZh(maxDailyTokens)}</span>
                    <span>{fmtTokensZh(Math.round(maxDailyTokens / 2))}</span>
                    <span>0</span>
                  </div>

                  <div className="ub8-bars-canvas">
                    <div className="ub8-gridlines" aria-hidden="true">
                      <div className="ub8-gridline" />
                      <div className="ub8-gridline" />
                      <div className="ub8-gridline solid" />
                    </div>

                    <div
                      className={`ub8-bars-row${dailySeries.length <= 8 ? ' compact' : ''}`}
                      role="img"
                      aria-label="每日 Token 消耗堆叠柱状图"
                    >
                      {dailySeries.map((day, idx) => {
                        const freshInput = Math.max(0, day.promptTokens - day.cachedTokens);
                        const cachedInput = Math.min(day.promptTokens, Math.max(0, day.cachedTokens));
                        const ioSegments = [
                          { key: 'cached', tokens: cachedInput, color: 'var(--ok)' },
                          { key: 'fresh', tokens: freshInput, color: 'var(--ub8-c1)' },
                          { key: 'output', tokens: day.completionTokens, color: 'var(--ub8-c3)' },
                        ].filter((s) => s.tokens > 0);

                        return (
                          <div
                            key={day.date}
                            className={`ub8-day-col${hoveredDayIdx === idx ? ' active' : ''}`}
                            tabIndex={0}
                            onMouseEnter={() => setHoveredDayIdx(idx)}
                            onMouseLeave={() => setHoveredDayIdx(null)}
                            onFocus={() => setHoveredDayIdx(idx)}
                            onBlur={() => setHoveredDayIdx(null)}
                            aria-label={`${day.date}：${fmtTokensZh(day.totalTokens)} Token，${day.requests} 次请求`}
                          >
                            <div className="ub8-day-track">
                              {day.totalTokens > 0 ? (
                                dailyMode === 'model' ? (
                                  day.modelSegments.map((seg) => (
                                    <div
                                      key={seg.model}
                                      className="ub8-day-seg"
                                      style={{
                                        height: `${Math.max(1.5, (seg.tokens / maxDailyTokens) * 100)}%`,
                                        background: seg.color,
                                      }}
                                    />
                                  ))
                                ) : (
                                  ioSegments.map((seg) => (
                                    <div
                                      key={seg.key}
                                      className="ub8-day-seg"
                                      style={{
                                        height: `${Math.max(1.5, (seg.tokens / maxDailyTokens) * 100)}%`,
                                        background: seg.color,
                                      }}
                                    />
                                  ))
                                )
                              ) : (
                                <div className="ub8-day-zero" />
                              )}
                            </div>
                            <span className={`ub8-day-label${day.isToday ? ' today' : ''}`}>
                              {day.label}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </div>

                <div className="ub8-daily-foot">
                  {dailyMode === 'model' ? (
                    <div className="ub8-inline-legend">
                      {donutSegments.slice(0, 5).map((seg) => (
                        <span key={seg.model} className="ub8-inline-legend-item">
                          <span className="ub8-swatch" style={{ background: seg.color }} />
                          <span className="mono">{seg.model}</span>
                        </span>
                      ))}
                    </div>
                  ) : (
                    <div className="ub8-inline-legend">
                      <span className="ub8-inline-legend-item">
                        <span className="ub8-swatch" style={{ background: 'var(--ok)' }} />
                        <span>缓存命中复用</span>
                      </span>
                      <span className="ub8-inline-legend-item">
                        <span className="ub8-swatch" style={{ background: 'var(--ub8-c1)' }} />
                        <span>新增输入 Token</span>
                      </span>
                      <span className="ub8-inline-legend-item">
                        <span className="ub8-swatch" style={{ background: 'var(--ub8-c3)' }} />
                        <span>输出生成 Token</span>
                      </span>
                    </div>
                  )}
                  <span className="muted tnum">共 {dailySeries.length} 天窗口</span>
                </div>
              </div>
            )}
          </div>
        </section>

        {/* 5A. Bottom Section A: 重点对话账单 (Top 25 Expandable Sessions) */}
        <section className="ub8-table-card" data-testid="usage-conversations-table">
          <div className="ub8-table-head-bar">
            <div className="ub8-panel-title-group">
              <span className="ub8-panel-title">重点对话账单</span>
              <span className="ub8-panel-sub">
                {convSort === 'tokens' && '按累计 Token 消耗降序排列 · 点击行展开模型与工具耗时拆解'}
                {convSort === 'duration' && '按端到端总耗时降序排列 · 点击行展开模型与工具耗时拆解'}
                {convSort === 'faults' && '按工具报错与重试次数降序排列 · 点击行展开故障明细'}
              </span>
            </div>
            <div className="ub8-pill-group" role="group" aria-label="重点对话账单排序">
              <button
                type="button"
                className={`ub8-pill${convSort === 'tokens' ? ' active' : ''}`}
                data-testid="usage-conv-sort-tokens"
                onClick={() => setConvSort('tokens')}
              >
                Token 消耗 ↓
              </button>
              <button
                type="button"
                className={`ub8-pill${convSort === 'duration' ? ' active' : ''}`}
                data-testid="usage-conv-sort-duration"
                onClick={() => setConvSort('duration')}
              >
                总耗时 ↓
              </button>
              <button
                type="button"
                className={`ub8-pill${convSort === 'faults' ? ' active' : ''}`}
                data-testid="usage-conv-sort-faults"
                onClick={() => setConvSort('faults')}
              >
                故障数 ↓
              </button>
            </div>
          </div>

          {sortedConversations.length === 0 ? (
            <div className="ub8-empty-box">当前筛选条件下暂无已归档的会话或调用账单。</div>
          ) : (
            <div className="data-table-wrap">
              <table className="ub8-conv-table">
                <thead>
                  <tr>
                    <th>排名 · 会话 / 归属</th>
                    <th style={{ width: '9%' }}>来源</th>
                    <th style={{ width: '20%' }}>主用模型</th>
                    <th style={{ width: '9%', textAlign: 'right' }}>请求数</th>
                    <th style={{ width: '13%', textAlign: 'right' }}>Token 消耗</th>
                    <th style={{ width: '8%', textAlign: 'right' }}>总耗时</th>
                    <th className="ub8-conv-status-col">状态</th>
                    <th style={{ width: 28 }} aria-label="展开详情" />
                  </tr>
                </thead>
                <tbody>
                  {sortedConversations.map((c, idx) => {
                    const rowKey = `${c.id}::${c.source}::${c.model}`;
                    const isOpen = expandedConvKey === rowKey;
                    const relPct = Math.max(
                      4,
                      Math.min(100, Math.round((safeNum(c.totalTokens) / maxConvTokens) * 100)),
                    );
                    const totalMs = Math.max(0, safeNum(c.modelMs) + safeNum(c.toolMs));
                    const modelSharePct =
                      totalMs > 0 ? clampPct((safeNum(c.modelMs) / totalMs) * 100) : 100;
                    const toolSharePct = Math.max(0, 100 - modelSharePct);
                    const cachePct =
                      safeNum(c.promptTokens) > 0
                        ? clampPct((safeNum(c.cachedTokens) / safeNum(c.promptTokens)) * 100)
                        : 0;

                    return (
                      <React.Fragment key={rowKey}>
                        <tr
                          className={`ub8-conv-row${isOpen ? ' expanded' : ''}`}
                          onClick={() => setExpandedConvKey(isOpen ? null : rowKey)}
                          tabIndex={0}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault();
                              setExpandedConvKey(isOpen ? null : rowKey);
                            }
                          }}
                          aria-expanded={isOpen}
                        >
                          <td>
                            <div className="ub8-conv-title-cell">
                              <span className={`ub8-rank-badge${idx === 0 ? ' gold' : ''}`}>
                                #{idx + 1}
                              </span>
                              <span className="ub8-conv-title" title={`${c.title} (${c.id})`}>
                                {c.title}
                              </span>
                            </div>
                          </td>
                          <td>
                            <span className={`ub8-src-tag ${sourceCssClass(c.source)}`}>
                              {sourceShortLabel(c.source)}
                            </span>
                          </td>
                          <td className="mono ellipsis" title={c.model}>
                            {c.model}
                          </td>
                          <td className="tnum" style={{ textAlign: 'right' }}>
                            {fmtInt(c.requests)} 次
                          </td>
                          <td>
                            <div className="ub8-token-bar-cell">
                              <span className="mono tnum">{fmtTokensZh(c.totalTokens)}</span>
                              <div className="ub8-token-rel-track" aria-hidden="true">
                                <div
                                  className="ub8-token-rel-fill"
                                  style={{ width: `${relPct}%` }}
                                />
                              </div>
                            </div>
                          </td>
                          <td className="mono tnum" style={{ textAlign: 'right' }}>
                            {fmtDuration(c.totalDurationMs)}
                          </td>
                          <td className="ub8-conv-status-col">
                            {c.toolErrors > 0 ? (
                              <span className="chip chip-danger">{fmtInt(c.toolErrors)} 次报错</span>
                            ) : c.retries > 0 ? (
                              <span className="chip chip-warn">{fmtInt(c.retries)} 次重试</span>
                            ) : (
                              <span className="chip chip-ok">顺畅</span>
                            )}
                          </td>
                          <td style={{ textAlign: 'center' }}>
                            <ChevronRight size={14} className="ub8-chevron" />
                          </td>
                        </tr>

                        {isOpen && (
                          <tr>
                            <td colSpan={8} className="ub8-conv-detail-cell">
                              <div className="ub8-conv-detail">
                                <div className="ub8-conv-detail-head">
                                  <span>
                                    <strong>耗时构成拆解</strong> · {sourceFullLabel(c.source)} ·
                                    最近活跃{' '}
                                    {c.lastAt
                                      ? new Date(normalizeEpochMs(c.lastAt)).toLocaleString('zh-CN')
                                      : '—'}
                                  </span>
                                  <span className="ub8-inline-legend">
                                    <span className="ub8-inline-legend-item">
                                      <span
                                        className="ub8-swatch"
                                        style={{ background: 'var(--ub8-c1)' }}
                                      />
                                      模型推理 {fmtDuration(c.modelMs)} ({modelSharePct.toFixed(0)}%)
                                    </span>
                                    <span className="ub8-inline-legend-item">
                                      <span
                                        className="ub8-swatch"
                                        style={{ background: 'var(--ub8-c2)' }}
                                      />
                                      工具执行 {fmtDuration(c.toolMs)} ({toolSharePct.toFixed(0)}%)
                                    </span>
                                  </span>
                                </div>

                                <div className="ub8-bar-track" style={{ height: 8 }}>
                                  <div
                                    className="ub8-bar-fill"
                                    style={{
                                      width: `${modelSharePct}%`,
                                      background: 'var(--ub8-c1)',
                                    }}
                                  />
                                  <div
                                    className="ub8-bar-fill"
                                    style={{
                                      width: `${toolSharePct}%`,
                                      background: 'var(--ub8-c2)',
                                    }}
                                  />
                                </div>

                                <div className="ub8-conv-metrics-grid">
                                  <div className="ub8-conv-metric-box">
                                    <span className="ub8-conv-metric-label">首字延迟均值 (TTFT)</span>
                                    <span className="ub8-conv-metric-val mono">
                                      {c.avgTtftMs > 0 ? fmtDuration(c.avgTtftMs) : '—'}
                                    </span>
                                  </div>
                                  <div className="ub8-conv-metric-box">
                                    <span className="ub8-conv-metric-label">思考推导 Token</span>
                                    <span className="ub8-conv-metric-val mono">
                                      {fmtTokensZh(c.reasoningTokens)} (
                                      {c.completionTokens > 0
                                        ? `${clampPct((c.reasoningTokens / c.completionTokens) * 100).toFixed(1)}%`
                                        : '0.0%'}
                                      )
                                    </span>
                                  </div>
                                  <div className="ub8-conv-metric-box">
                                    <span className="ub8-conv-metric-label">前缀缓存命中率</span>
                                    <span className="ub8-conv-metric-val mono">
                                      {cachePct.toFixed(1)}%（复用 {fmtTokensZh(c.cachedTokens)}）
                                    </span>
                                  </div>
                                  <div className="ub8-conv-metric-box">
                                    <span className="ub8-conv-metric-label">工具调用与重试</span>
                                    <span className="ub8-conv-metric-val mono">
                                      {fmtInt(c.toolCalls)} 次调用
                                      {c.toolErrors > 0 ? ` · ${fmtInt(c.toolErrors)} 报错` : ''}
                                      {c.retries > 0 ? ` · ${fmtInt(c.retries)} 重试` : ''}
                                    </span>
                                  </div>
                                  <div className="ub8-conv-metric-box">
                                    <span className="ub8-conv-metric-label">输入 / 输出明细</span>
                                    <span className="ub8-conv-metric-val mono">
                                      入 {fmtTokensZh(c.promptTokens)} · 出{' '}
                                      {fmtTokensZh(c.completionTokens)}
                                    </span>
                                  </div>
                                </div>
                              </div>
                            </td>
                          </tr>
                        )}
                      </React.Fragment>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>

        {/* 5B. Bottom Section B: 请求明细记录 (Server-Side Paginated Ledger) */}
        <section className="ub8-table-card" data-testid="usage-recent-table">
          <div className="ub8-table-head-bar">
            <div className="ub8-panel-title-group">
              <span className="ub8-panel-title">请求明细记录</span>
              <span className="ub8-panel-sub">
                服务端全量分页查询 ·{' '}
                {totalRecentCount === 0
                  ? '0 条记录'
                  : `当前显示第 ${fmtInt(rowRangeStart)}–${fmtInt(rowRangeEnd)} 条 / 共 ${fmtInt(totalRecentCount)} 条`}
              </span>
            </div>

            <div className="ub8-toolbar-group">
              <select
                className="select ub8-select tnum"
                aria-label="每页显示条数"
                value={pageSize}
                onChange={(e) => setPageSize(Number(e.target.value))}
              >
                <option value={25}>25 条 / 页</option>
                <option value={50}>50 条 / 页</option>
                <option value={100}>100 条 / 页</option>
              </select>

              {totalPages > 1 && (
                <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <button
                    type="button"
                    className="btn btn-xs"
                    disabled={currentPage <= 1 || loading}
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                    aria-label="上一页"
                  >
                    <ChevronLeft size={13} />
                  </button>
                  <span className="chip mono tnum">
                    {currentPage} / {totalPages}
                  </span>
                  <button
                    type="button"
                    className="btn btn-xs"
                    disabled={currentPage >= totalPages || loading}
                    onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                    aria-label="下一页"
                  >
                    <ChevronRight size={13} />
                  </button>
                </div>
              )}
            </div>
          </div>

          {recentRows.length === 0 ? (
            <div className="ub8-empty-box">当前筛选条件下暂无请求调用记录。</div>
          ) : (
            <div className="data-table-wrap">
              <table className="ub8-recent-table">
                <thead>
                  <tr>
                    <th>时间</th>
                    <th>来源</th>
                    <th>模型</th>
                    <th className="num">输入</th>
                    <th className="num">缓存</th>
                    <th className="num">输出</th>
                    <th className="num">思考</th>
                    <th className="num">TTFT</th>
                    <th className="num">速率</th>
                    <th className="num">耗时</th>
                    <th className="num">状态</th>
                    <th>{isAdmin ? '密钥 / 用户' : 'API Key'}</th>
                  </tr>
                </thead>
                <tbody>
                  {recentRows.map((row) => {
                    const cached = safeNum(row.cachedTokens);
                    const reasoning = safeNum(row.reasoningTokens);
                    const ttft = safeNum(row.ttftMs);
                    const tps = safeNum(row.decodeTps);
                    const isErr = row.statusCode >= 400 || row.statusCode === 0;
                    const keyLabel = row.apiKeyId
                      ? keyNameMap.get(row.apiKeyId) || `${row.apiKeyId.slice(0, 8)}…`
                      : '控制台';
                    const userLabel = row.userId
                      ? userNameMap.get(row.userId) || row.userId
                      : '';
                    const identityText =
                      isAdmin && userLabel ? `${userLabel} · ${keyLabel}` : keyLabel;

                    return (
                      <tr key={row.id}>
                        <td
                          className="mono secondary"
                          title={new Date(normalizeEpochMs(row.createdAt)).toLocaleString('zh-CN')}
                        >
                          {shortDateTime(row.createdAt)}
                        </td>
                        <td>
                          <span className={`ub8-src-tag ${sourceCssClass(row.source)}`}>
                            {sourceShortLabel(row.source)}
                          </span>
                        </td>
                        <td className="mono ub8-model-cell" title={row.model}>
                          {row.model}
                        </td>
                        <td className="num mono">{fmtInt(row.promptTokens)}</td>
                        <td className="num mono secondary">
                          {cached > 0 ? fmtInt(cached) : '—'}
                        </td>
                        <td className="num mono">{fmtInt(row.completionTokens)}</td>
                        <td className="num mono secondary">
                          {reasoning > 0 ? fmtInt(reasoning) : '—'}
                        </td>
                        <td className="num mono secondary">
                          {ttft > 0 ? fmtDuration(ttft) : '—'}
                        </td>
                        <td className="num mono secondary">
                          {tps > 0 ? `${tps.toFixed(1)}` : '—'}
                        </td>
                        <td className="num mono">{fmtDuration(row.durationMs)}</td>
                        <td className="num">
                          <span className={`chip mono ${isErr ? 'chip-danger' : 'chip-ok'}`}>
                            {row.statusCode}
                          </span>
                        </td>
                        <td className="secondary ub8-identity-cell" title={identityText}>
                          {identityText}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {totalPages > 1 && (
            <div className="ub8-pagination">
              <span className="tnum">
                每页 {effectivePageSize} 条 · 第 {currentPage} / {totalPages} 页（共{' '}
                {fmtInt(totalRecentCount)} 条）
              </span>
              <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <button
                  type="button"
                  className="btn btn-xs"
                  disabled={currentPage <= 1 || loading}
                  onClick={() => setPage(1)}
                >
                  首页
                </button>
                <button
                  type="button"
                  className="btn btn-xs"
                  disabled={currentPage <= 1 || loading}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                >
                  <ChevronLeft size={13} />
                  上一页
                </button>
                <span className="chip mono tnum">
                  {currentPage} / {totalPages}
                </span>
                <button
                  type="button"
                  className="btn btn-xs"
                  disabled={currentPage >= totalPages || loading}
                  onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                >
                  下一页
                  <ChevronRight size={13} />
                </button>
                <button
                  type="button"
                  className="btn btn-xs"
                  disabled={currentPage >= totalPages || loading}
                  onClick={() => setPage(totalPages)}
                >
                  末页
                </button>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};

export default UsageView;
