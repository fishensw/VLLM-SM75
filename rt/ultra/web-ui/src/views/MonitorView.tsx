import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Pause,
  Play,
  Terminal,
  Zap,
} from 'lucide-react';
import '../styles/monitor-b8.css';
import { api } from '../api/client';
import type {
  DiagnosticsPlan,
  DoctorReport,
  EffectiveRuntimeConfig,
  GpuInfo,
  GpuTelemetryEvent,
  HardwareSnapshot,
  MetricsTickEvent,
  MonitorSnapshot,
  MonitorWindow,
  PrefillStageTelemetry,
} from '../api/types';
import {
  DualAxisKvQueueChart,
  DualAxisSpecTrendChart,
  DualAxisThroughputChart,
  fmtHistVal,
  SpecDecodeEffectCard,
  UnifiedLatencyDistChart,
  UnifiedLengthDistChart,
  type SparkPoint,
  type SpecPosBar,
  type UnifiedBucket,
  type UnifiedHistogram,
  type UnifiedSeriesPoint,
} from '../components/MonitorCharts';
import { CacheEngineStrip } from '../components/monitor/CacheEngineStrip';
import { DiagnosticsDrawer, type DiagTab } from '../components/monitor/DiagnosticsDrawer';
import { GpuCardGrid } from '../components/monitor/GpuCardGrid';
import { useApp } from '../state/AppContext';

const VALID_DIAG_TABS = new Set<DiagTab>(['logs', 'doctor', 'plan', 'p2p', 'config', 'prefill']);
const MAX_SPARK_POINTS = 150;

const WINDOW_OPTIONS: Array<{ value: '60' | '300' | '900' | 'all'; label: string }> = [
  { value: '60', label: '1m' },
  { value: '300', label: '5m' },
  { value: '900', label: '15m' },
  { value: 'all', label: '累计' },
];

const LATENCY_META: Array<{ match: string; key: string; label: string; unit: string }> = [
  { match: 'time_to_first_token_seconds', key: 'ttft', label: 'TTFT 首字延迟', unit: 's' },
  { match: 'inter_token_latency_seconds', key: 'itl', label: 'ITL 字符间隔', unit: 's' },
  { match: 'e2e_request_latency_seconds', key: 'e2e', label: 'E2E 端到端耗时', unit: 's' },
  { match: 'request_time_per_output_token_seconds', key: 'per_output_tok', label: '单 Token 生成耗时', unit: 's' },
];

const LENGTH_META: Array<{ match: string; key: string; label: string; unit: string }> = [
  { match: 'request_prompt_tokens', key: 'prompt_tokens', label: 'Prompt 输入长度分布', unit: 'tok' },
  { match: 'request_generation_tokens', key: 'generation_tokens', label: 'Generation 输出长度分布', unit: 'tok' },
];

function asNum(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

function asStr(v: unknown): string | null {
  return typeof v === 'string' && v.trim() ? v : null;
}

function asRec(v: unknown): Record<string, unknown> | null {
  return v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
}

function normalizeHistBuckets(raw: unknown): UnifiedBucket[] {
  if (!Array.isArray(raw)) return [];
  return raw.map((item) => {
    const o = asRec(item) || {};
    return {
      le: String(o.le ?? ''),
      lower: asNum(o.lower) ?? undefined,
      upper: asNum(o.upper),
      count: asNum(o.count) ?? asNum(o.delta) ?? 0,
      pct: asNum(o.pct) ?? 0,
    };
  });
}

function normalizeHistograms(
  raw: unknown,
  metaList: Array<{ match: string; key: string; label: string; unit: string }>,
): UnifiedHistogram[] {
  const out: UnifiedHistogram[] = [];
  const appendEntry = (name: string, obj: Record<string, unknown>) => {
    const meta = metaList.find((m) => name.includes(m.match) || name.toLowerCase() === m.key);
    out.push({
      key: meta?.key || name,
      label: asStr(obj.label) || meta?.label || name,
      unit: asStr(obj.unit) || meta?.unit || 's',
      count: asNum(obj.count) ?? 0,
      sum: asNum(obj.sum),
      mean: asNum(obj.mean),
      p50: asNum(obj.p50),
      p90: asNum(obj.p90),
      p99: asNum(obj.p99),
      p50Overflow: Boolean(obj.p50Overflow),
      p90Overflow: Boolean(obj.p90Overflow),
      p99Overflow: Boolean(obj.p99Overflow),
      buckets: normalizeHistBuckets(obj.buckets),
    });
  };

  if (Array.isArray(raw)) {
    for (const item of raw) {
      const o = asRec(item);
      if (o) appendEntry(asStr(o.name) || asStr(o.key) || 'hist', o);
    }
  } else {
    const map = asRec(raw);
    if (map) {
      for (const [k, v] of Object.entries(map)) {
        const o = asRec(v);
        if (o) appendEntry(k, o);
      }
    }
  }

  out.sort((a, b) => {
    const ia = metaList.findIndex((m) => m.key === a.key);
    const ib = metaList.findIndex((m) => m.key === b.key);
    if (ia === -1 && ib === -1) return a.key.localeCompare(b.key);
    if (ia === -1) return 1;
    if (ib === -1) return -1;
    return ia - ib;
  });
  return out;
}

function normalizeSeries(
  snap: MonitorSnapshot | null,
  fallbackSeries: Array<{
    t: number;
    prefill: number | null;
    decode: number | null;
    kv: number | null;
    running: number;
    waiting: number;
    cacheHit: number | null;
  }>,
): UnifiedSeriesPoint[] {
  const raw = snap?.series;
  if (Array.isArray(raw) && raw.length >= 2) {
    return raw.map((item) => {
      const o = item as unknown as Record<string, unknown>;
      return {
        ts: asNum(o.ts) ?? asNum(o.t) ?? Date.now(),
        prefill: asNum(o.prefillTps) ?? asNum(o.prefill),
        decode: asNum(o.decodeTps) ?? asNum(o.decode),
        kvPct: asNum(o.kvPct) ?? asNum(o.kv),
        prefixHitPct: asNum(o.prefixHitPct) ?? asNum(o.cacheHit),
        running: asNum(o.running),
        waiting: asNum(o.waiting),
        specAcceptPct: asNum(o.specAcceptPct) ?? asNum(o.spec_accept_pct),
        specAcceptLen: asNum(o.specAcceptLen) ?? asNum(o.spec_accept_len),
        ttftP50Ms: asNum(o.ttftP50Ms) ?? asNum(o.ttft_p50_ms) ?? asNum(o.ttftMs),
        itlP50Ms: asNum(o.itlP50Ms) ?? asNum(o.itl_p50_ms),
        e2eP50Ms: asNum(o.e2eP50Ms) ?? asNum(o.e2e_p50_ms) ?? asNum(o.e2eMs),
        gap: Boolean(o.gap),
      };
    });
  }
  return fallbackSeries.map((p) => ({
    ts: p.t,
    prefill: p.prefill,
    decode: p.decode,
    kvPct: p.kv,
    prefixHitPct: p.cacheHit,
    running: p.running,
    waiting: p.waiting,
    specAcceptPct: null,
    specAcceptLen: null,
    ttftP50Ms: null,
    itlP50Ms: null,
    e2eP50Ms: null,
    gap: false,
  }));
}

function fmtTimestamp(ts: number): string {
  const ms = ts < 1e12 ? ts * 1000 : ts;
  return new Date(ms).toLocaleTimeString();
}

async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // fallback below
  }
  try {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.left = '-9999px';
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand('copy');
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}

interface FrozenLiveState {
  snapshot: MonitorSnapshot | null;
  gpuTelemetry: GpuTelemetryEvent | null;
  metricsTick: MetricsTickEvent | null;
  metricsSeries: Array<{
    t: number;
    prefill: number | null;
    decode: number | null;
    kv: number | null;
    running: number;
    waiting: number;
    cacheHit: number | null;
  }>;
  sparkMap: Map<number, SparkPoint[]>;
}

const MonitorView: React.FC = () => {
  const {
    isAdmin,
    gpuTelemetry,
    metricsTick,
    metricsSeries,
    runtime,
    monitorDrawerRequest,
    requestMonitorDrawer,
    toast,
  } = useApp();

  const [win, setWin] = useState<'60' | '300' | '900' | 'all'>('300');
  const [paused, setPaused] = useState(false);

  const [snapshot, setSnapshot] = useState<MonitorSnapshot | null>(null);
  const [hwSnap, setHwSnap] = useState<HardwareSnapshot | null>(null);
  const [powerState, setPowerState] = useState<Record<string, unknown> | null>(null);
  const [p8Busy, setP8Busy] = useState(false);

  // Unified distribution unit toggle (% | count)
  const [distUnit, setDistUnit] = useState<'pct' | 'count'>('pct');

  // Dismissible counter-reset pill tracking (one-shot toast + 15s local auto-dismiss)
  const seenResetRef = useRef<number | null>(null);
  const [dismissedResetAt, setDismissedResetAt] = useState<number | null>(null);
  const [autoHiddenResetAt, setAutoHiddenResetAt] = useState<number | null>(null);

  // Fallback power fetch guard (never poll every 6s when SSE delivers powerState)
  const powerFallbackDoneRef = useRef(false);

  // Client-side GPU 5m dual sparkline ring buffer (works for both admin & non-admin!)
  const sparkRingRef = useRef<Map<number, SparkPoint[]>>(new Map());
  const [sparkRev, setSparkRev] = useState(0);

  // Frozen state snapshot when paused === true (TRULY freezes all SSE updates!)
  const [frozen, setFrozen] = useState<FrozenLiveState | null>(null);
  const pausedRef = useRef(paused);
  pausedRef.current = paused;

  // Diagnostics 6-Tab Drawer
  const [diagOpen, setDiagOpen] = useState(false);
  const [diagTab, setDiagTab] = useState<DiagTab>('logs');
  const [diagBusy, setDiagBusy] = useState(false);
  const [logText, setLogText] = useState('');
  const [logOffset, setLogOffset] = useState(0);
  const [logAutoScroll, setLogAutoScroll] = useState(true);
  const [doctorRes, setDoctorRes] = useState<DoctorReport | null>(null);
  const [planRes, setPlanRes] = useState<DiagnosticsPlan | null>(null);
  const [p2pSnap, setP2pSnap] = useState<HardwareSnapshot | null>(null);
  const [effConfig, setEffConfig] = useState<EffectiveRuntimeConfig | null>(null);
  const [previewCmd, setPreviewCmd] = useState<string>('');

  const activeProfileId = runtime?.profile || runtime?.runningProfile?.id || '';
  const activeSpecMethod = runtime?.runningProfile?.rtConfig?.spec_method || 'off';
  const specCapable = Boolean(activeProfileId && activeSpecMethod && activeSpecMethod !== 'off');

  // Seed ring buffer helper
  const seedSparkHistory = useCallback((rawHistory: unknown) => {
    const histObj = asRec(rawHistory);
    if (!histObj) return;
    let changed = false;
    for (const [k, v] of Object.entries(histObj)) {
      const idx = Number(k);
      if (!Number.isFinite(idx) || !Array.isArray(v) || v.length === 0) continue;
      const seeded: SparkPoint[] = v.map((pt) => {
        const o = asRec(pt) || {};
        return {
          ts: asNum(o.ts) ?? asNum(o.t) ?? asNum(o.time) ?? 0,
          utilPct: asNum(o.utilPct) ?? asNum(o.util),
          vramPct: asNum(o.vramPct) ?? asNum(o.memPct),
          tempC: asNum(o.tempC) ?? asNum(o.temp),
        };
      });
      const existing = sparkRingRef.current.get(idx) || [];
      if (existing.length < seeded.length) {
        sparkRingRef.current.set(idx, seeded.slice(-MAX_SPARK_POINTS));
        changed = true;
      }
    }
    if (changed) setSparkRev((r) => r + 1);
  }, []);

  const loadSnapshot = useCallback(async () => {
    try {
      const data = await api.getMonitorSnapshot(win as MonitorWindow, activeProfileId || undefined);
      setSnapshot(data);
      const snapHw = asRec((data as Record<string, unknown>).hardware);
      if (snapHw?.history) {
        seedSparkHistory(snapHw.history);
      }
    } catch {
      // keep existing live SSE state smoothly
    }
  }, [win, activeProfileId, seedSparkHistory]);
  const loadSnapshotRef = useRef(loadSnapshot);
  loadSnapshotRef.current = loadSnapshot;

  const loadHardwareOnce = useCallback(async () => {
    if (!isAdmin) return;
    try {
      const data = await api.getHardware(false, false);
      setHwSnap(data);
      if (data.history) seedSparkHistory(data.history);
    } catch {
      // fallback to gpuTelemetry SSE
    }
  }, [isAdmin, seedSparkHistory]);

  const loadPower = useCallback(async () => {
    if (!isAdmin) return;
    try {
      const res = await api.getPower();
      setPowerState(res.state || null);
    } catch {
      // ignore
    }
  }, [isAdmin]);

  // Initial & window-change fetch (deduplicated single /hardware call)
  useEffect(() => {
    void loadSnapshot();
  }, [loadSnapshot]);

  useEffect(() => {
    void loadHardwareOnce();
  }, [loadHardwareOnce]);

  // One-shot fallback power fetch only when SSE gpuTelemetry.powerState is missing
  useEffect(() => {
    if (!isAdmin || powerFallbackDoneRef.current || gpuTelemetry?.powerState) return;
    powerFallbackDoneRef.current = true;
    void loadPower();
  }, [isAdmin, gpuTelemetry?.powerState, loadPower]);

  // Snapshot polling loop (paused stops fetches cleanly; NO 6s power polling!)
  useEffect(() => {
    if (paused) return;
    const tSnap = window.setInterval(() => {
      void loadSnapshot();
    }, 2000);
    return () => {
      window.clearInterval(tSnap);
    };
  }, [paused, loadSnapshot]);

  // Append SSE gpu_telemetry samples to client-side sparkline ring buffer (respects pause!)
  useEffect(() => {
    if (paused || !gpuTelemetry?.gpus?.length) return;
    const ts = gpuTelemetry.time || Date.now();
    let updated = false;
    for (const g of gpuTelemetry.gpus) {
      const vramPct =
        g.usedMiB !== null && g.totalMiB !== null && g.totalMiB > 0
          ? Math.min(100, Math.max(0, (g.usedMiB / g.totalMiB) * 100))
          : null;
      const pt: SparkPoint = {
        ts,
        utilPct: g.util ?? null,
        vramPct,
        tempC: g.temp ?? null,
      };
      const cur = sparkRingRef.current.get(g.index) || [];
      if (cur.length > 0 && cur[cur.length - 1].ts === ts) continue;
      const next = [...cur, pt];
      sparkRingRef.current.set(g.index, next.length > MAX_SPARK_POINTS ? next.slice(-MAX_SPARK_POINTS) : next);
      updated = true;
    }
    if (updated) setSparkRev((r) => r + 1);
  }, [gpuTelemetry, paused]);

  // React to global monitorDrawerRequest from TopBar / AppContext
  useEffect(() => {
    if (!monitorDrawerRequest) return;
    const req = String(monitorDrawerRequest).toLowerCase() as DiagTab;
    const nextTab: DiagTab = VALID_DIAG_TABS.has(req) ? req : 'logs';
    setDiagTab(nextTab);
    setDiagOpen(true);
    requestMonitorDrawer(null);
  }, [monitorDrawerRequest, requestMonitorDrawer]);

  // Toggle Pause — snapshot current live state so UI stays strictly frozen
  const handleTogglePause = () => {
    if (!paused) {
      const clonedSpark = new Map<number, SparkPoint[]>();
      sparkRingRef.current.forEach((pts, k) => clonedSpark.set(k, [...pts]));
      setFrozen({
        snapshot,
        gpuTelemetry,
        metricsTick,
        metricsSeries: [...metricsSeries],
        sparkMap: clonedSpark,
      });
      setPaused(true);
    } else {
      setPaused(false);
      setFrozen(null);
      void loadSnapshot();
      if (!gpuTelemetry?.powerState) void loadPower();
    }
  };

  // Active (possibly frozen) data sources
  const displaySnap = paused && frozen ? frozen.snapshot : snapshot;
  const dispSnapshot = displaySnap;
  const dispGpuTel = paused && frozen ? frozen.gpuTelemetry : gpuTelemetry;
  const dispTick = paused && frozen ? frozen.metricsTick : metricsTick;
  const dispSeriesRaw = paused && frozen ? frozen.metricsSeries : metricsSeries;
  const prefillStages: PrefillStageTelemetry | null = displaySnap?.prefillStages ?? null;

  const sparkMap = useMemo(() => {
    if (paused && frozen) return frozen.sparkMap;
    void sparkRev;
    return new Map(sparkRingRef.current);
  }, [paused, frozen, sparkRev]);

  // Diagnostics drawer loaders
  const fetchLogsIncremental = useCallback(
    async (fromOffset: number, replace = false) => {
      if (!isAdmin) return;
      try {
        const res = activeProfileId
          ? await api.getProfileLogs(activeProfileId, fromOffset)
          : await api.getLogs(undefined, fromOffset);
        if (replace || res.reset) {
          setLogText(res.text || '');
        } else if (res.text) {
          setLogText((prev) => {
            const combined = prev + res.text;
            return combined.length > 260_000 ? combined.slice(-260_000) : combined;
          });
        }
        setLogOffset(res.offset ?? fromOffset);
      } catch {
        // ignore transient poll error
      }
    },
    [isAdmin, activeProfileId],
  );

  const refreshDiagnostics = useCallback(
    async (target: DiagTab) => {
      if (target === 'prefill') {
        if (pausedRef.current) return;
        setDiagBusy(true);
        try {
          await loadSnapshotRef.current();
        } finally {
          setDiagBusy(false);
        }
        return;
      }
      if (!isAdmin) return;
      setDiagBusy(true);
      try {
        if (target === 'logs') {
          await fetchLogsIncremental(0, true);
        } else if (target === 'doctor') {
          setDoctorRes(await api.getDoctor());
        } else if (target === 'plan') {
          setPlanRes(await api.getPlan());
        } else if (target === 'p2p') {
          const hw = await api.getHardware(true, true);
          setP2pSnap(hw);
          setHwSnap(hw);
        } else if (target === 'config') {
          const [eff, prev] = await Promise.allSettled([
            api.getEffectiveRuntimeConfig(),
            activeProfileId ? api.previewProfile(activeProfileId) : Promise.reject(new Error('no profile')),
          ]);
          if (eff.status === 'fulfilled') setEffConfig(eff.value);
          else setEffConfig(null);
          if (prev.status === 'fulfilled') {
            const cmd = Array.isArray(prev.value.displayCommand)
              ? prev.value.displayCommand.join(' ')
              : `${prev.value.bin || 'sm75-rt'} ${(prev.value.args || []).join(' ')}`;
            setPreviewCmd(cmd.trim());
          }
        }
      } catch (err) {
        toast(err instanceof Error ? err.message : '读取诊断信息失败', 'error');
      } finally {
        setDiagBusy(false);
      }
    },
    [isAdmin, activeProfileId, fetchLogsIncremental, toast],
  );

  useEffect(() => {
    if (!diagOpen) return;
    void refreshDiagnostics(diagTab);
  }, [diagOpen, diagTab, refreshDiagnostics]);

  // 1.5s incremental tail when logs tab is open
  useEffect(() => {
    if (!diagOpen || diagTab !== 'logs' || !isAdmin) return;
    const timer = window.setInterval(() => {
      void fetchLogsIncremental(logOffset, false);
    }, 1500);
    return () => window.clearInterval(timer);
  }, [diagOpen, diagTab, isAdmin, logOffset, fetchLogsIncremental]);

  const openDiagnostics = useCallback((target: DiagTab) => {
    setDiagTab(target);
    setDiagOpen(true);
  }, []);

  // Extract unified metrics from displayed snapshot
  const snapRaw = (dispSnapshot || {}) as Record<string, unknown>;
  const snapHw = asRec(snapRaw.hardware);
  const kpisRaw = asRec(snapRaw.kpis) || asRec(snapRaw.summary) || {};
  const totalsRaw = asRec(snapRaw.totals) || {};
  const kvCapRaw = asRec(snapRaw.kvCapacity) || asRec(snapRaw.gpuKv) || {};
  const cpuOffRaw = asRec(snapRaw.cpuOffload) || asRec(dispTick?.cpu_offload) || {};
  const l2Raw = asRec(snapRaw.l2State) || asRec(dispTick?.l2_state) || {};
  const ssdRaw = asRec(snapRaw.ssdKv) || asRec(dispTick?.ssd_kv) || {};
  const dpSharingRaw = asRec(snapRaw.dpSharing) || asRec(dispTick?.dp_sharing) || null;
  const specDecRaw = asRec(snapRaw.specDecode) || {};
  const specAccRaw = asRec(snapRaw.specAccounting) || asRec(dispTick?.spec_accounting) || {};
  const rtCfgInfo = asRec(snapRaw.runtimeConfigInfo) || {};

  const prefillAvg = asNum(kpisRaw.prefillAvg);
  const prefillPeak = asNum(kpisRaw.prefillPeak);

  const decodeAvg = asNum(kpisRaw.decodeAvg);
  const decodePeak = asNum(kpisRaw.decodePeak);

  const kvUsagePct =
    asNum(kpisRaw.kvUsagePct) ?? asNum(kpisRaw.kvPct) ?? asNum(kvCapRaw.usagePct) ?? dispTick?.kv ?? null;
  const usedBlocks = asNum(kvCapRaw.usedBlocks);
  const totalBlocks = asNum(kvCapRaw.totalBlocks) ?? asNum(kvCapRaw.numGpuBlocks);
  const totalKvTokens = asNum(kvCapRaw.totalTokens);

  // Strictly window-coherent prefix cache hit rate & cached token counters
  const winPrefixHitPct = asNum(kpisRaw.prefixHitPct) ?? asNum(kpisRaw.cacheHitPct);
  const cumPrefixHitPct = asNum(totalsRaw.prefixHitPct);
  const prefixIsCumulative = winPrefixHitPct === null && cumPrefixHitPct !== null;
  const displayPrefixHitPct = winPrefixHitPct ?? cumPrefixHitPct;
  const devCachedTok = asNum(kvCapRaw.deviceCachedTokens);
  const hostCachedTok = asNum(kvCapRaw.hostCachedTokens);

  const runningCount = asNum(kpisRaw.running) ?? dispTick?.running ?? 0;
  const waitingCount = asNum(kpisRaw.waiting) ?? dispTick?.waiting ?? 0;
  const preemptions =
    asNum(kpisRaw.preemptions) ?? asNum(totalsRaw.preemptions) ?? asNum(kvCapRaw.preemptionsTotal) ?? 0;

  const specDrafts = asNum(specDecRaw.drafts) ?? asNum(specAccRaw.verified);
  const specProposedTok = asNum(specDecRaw.draftTokens) ?? asNum(specAccRaw.proposed);
  const specAcceptedTok = asNum(specDecRaw.acceptedTokens) ?? asNum(specAccRaw.accepted);
  const effectiveSpecMethod =
    activeSpecMethod !== 'off' ? activeSpecMethod : asStr(rtCfgInfo.spec_method) || 'off';
  const effectiveSpecCapable =
    specCapable || (Boolean(effectiveSpecMethod) && effectiveSpecMethod !== 'off' && effectiveSpecMethod !== 'none');
  const specDataAvailable =
    Boolean(specDecRaw.available) ||
    (specProposedTok ?? 0) > 0 ||
    (specAcceptedTok ?? 0) > 0 ||
    (specDrafts ?? 0) > 0;
  const specEnabled = specDataAvailable || effectiveSpecCapable;
  const specAcceptPct =
    asNum(specDecRaw.acceptRatePct) ??
    asNum(specAccRaw.accept_rate) ??
    asNum(specAccRaw.acceptRate);
  const specMeanLen = asNum(specDecRaw.meanAcceptLength) ?? asNum(specAccRaw.mean_accepted_len);

  const specPositions: SpecPosBar[] = useMemo(() => {
    if (Array.isArray(specDecRaw.positions)) {
      return specDecRaw.positions.map((item) => {
        const o = asRec(item) || {};
        return {
          position: asNum(o.position) ?? asNum(o.pos) ?? 1,
          count: asNum(o.count) ?? asNum(o.accepted) ?? 0,
          proposed: asNum(o.proposed) ?? undefined,
          ratePct: asNum(o.ratePct) ?? asNum(o.rate_pct) ?? asNum(o.accept_rate),
        };
      });
    }
    if (Array.isArray(specAccRaw.per_pos)) {
      return specAccRaw.per_pos.map((item) => {
        const o = asRec(item) || {};
        return {
          position: asNum(o.pos) ?? asNum(o.position) ?? 1,
          count: asNum(o.accepted) ?? asNum(o.proposed) ?? 0,
          proposed: asNum(o.proposed) ?? undefined,
          ratePct: asNum(o.accept_rate),
        };
      });
    }
    return [];
  }, [specDecRaw.positions, specAccRaw.per_pos]);

  const unifiedSeries = useMemo(
    () => normalizeSeries(dispSnapshot, dispSeriesRaw),
    [dispSnapshot, dispSeriesRaw],
  );
  const hasSpecSeries = unifiedSeries.some(
    (p) => !p.gap && ((p.specAcceptPct ?? null) !== null || (p.specAcceptLen ?? null) !== null),
  );
  const showSpec = specEnabled || hasSpecSeries || specPositions.length > 0;

  const latencyHists = useMemo(
    () => normalizeHistograms(snapRaw.latencyHistograms, LATENCY_META),
    [snapRaw.latencyHistograms],
  );
  const lengthHists = useMemo(
    () => normalizeHistograms(snapRaw.lengthHistograms, LENGTH_META),
    [snapRaw.lengthHistograms],
  );

  const ttftHist = latencyHists.find((h) => h.key === 'ttft');
  const perOutHist = latencyHists.find((h) => h.key === 'per_output_tok') ?? latencyHists.find((h) => h.key === 'itl');
  const ttftP50RawMs = asNum(kpisRaw.ttftP50Ms);
  const ttftP50Text =
    ttftHist?.p50 != null
      ? fmtHistVal(ttftHist.p50, ttftHist.unit)
      : ttftP50RawMs !== null
        ? `${Math.round(ttftP50RawMs)} ms`
        : '—';
  const singleDecode =
    asNum(kpisRaw.singleDecodeTps) ??
    (perOutHist?.p50 && perOutHist.p50 > 0 ? 1 / perOutHist.p50 : null);

  // Merge GPU list from SSE (2s live) -> snapshot.hardware.gpus -> hwSnap.gpus
  const gpus: GpuInfo[] = useMemo(() => {
    if (dispGpuTel?.gpus && dispGpuTel.gpus.length > 0) return dispGpuTel.gpus;
    if (Array.isArray(snapHw?.gpus) && snapHw.gpus.length > 0) return snapHw.gpus as GpuInfo[];
    return hwSnap?.gpus || [];
  }, [dispGpuTel?.gpus, snapHw?.gpus, hwSnap?.gpus]);

  // Host RAM (fix free-vs-used bug: compute used = total - free) & PCIe sampling tooltip
  const hostRamGiB =
    asNum(snapHw?.hostRamGiB) ?? asNum(snapRaw.hostRamGiB) ?? asNum(hwSnap?.hostRamGiB);
  const hostRamFreeGiB =
    asNum(snapHw?.hostRamFreeGiB) ?? asNum(snapRaw.hostRamFreeGiB) ?? asNum(hwSnap?.hostRamFreeGiB);
  const usedRamGiB =
    hostRamGiB !== null && hostRamFreeGiB !== null
      ? Math.max(0, hostRamGiB - hostRamFreeGiB)
      : null;
  const pcieSampling =
    dispGpuTel?.pcieSampling || asStr(snapHw?.pcieSampling) || asStr(hwSnap?.pcieSampling) || null;

  // P-State & countdown (prefer SSE powerState over mount fallback)
  const effectivePower =
    (dispGpuTel?.powerState as Record<string, unknown> | null) || powerState || null;
  const allP8 = gpus.length > 0 && gpus.every((g) => (g.pstate || '').toUpperCase() === 'P8');
  const pstateCountdown =
    asNum(effectivePower?.idle_remaining) ??
    asNum(effectivePower?.idleRemaining) ??
    asNum(effectivePower?.idleSecsLeft) ??
    asNum(effectivePower?.countdown_secs) ??
    asNum(effectivePower?.idle_remaining_secs);

  // Coverage, freshness & counter-reset tracking
  const coverageSecs = asNum(snapRaw.coverageSecs) ?? asNum(hwSnap?.coverageSecs);
  const isFresh = dispSnapshot ? dispSnapshot.fresh !== false : true;
  const counterResetAt = asNum(snapRaw.counterResetAt);

  // One-shot toast & 15s auto-dismiss for counterResetAt
  useEffect(() => {
    if (counterResetAt === null) return;
    if (seenResetRef.current !== counterResetAt) {
      seenResetRef.current = counterResetAt;
      toast(
        `检测到引擎重启或计数器重置（${fmtTimestamp(counterResetAt)}），速率曲线已自动断点隔离。`,
        'warn',
      );
    }
    if (dismissedResetAt === counterResetAt || autoHiddenResetAt === counterResetAt) return;
    const timer = window.setTimeout(() => {
      setAutoHiddenResetAt(counterResetAt);
    }, 15_000);
    return () => window.clearTimeout(timer);
  }, [counterResetAt, dismissedResetAt, autoHiddenResetAt, toast]);

  const showResetPill =
    counterResetAt !== null &&
    dismissedResetAt !== counterResetAt &&
    autoHiddenResetAt !== counterResetAt;

  const hasDebugOverrides = Boolean(
    runtime?.debugOverridesActive ||
      rtCfgInfo.debug_overrides === '1' ||
      rtCfgInfo.debugOverrides === '1' ||
      rtCfgInfo.debugOverrides === true,
  );

  const handleForceP8 = async () => {
    setP8Busy(true);
    try {
      await api.triggerP8();
      toast('已下发立即进入 P8 低功耗指令', 'ok');
      if (!dispGpuTel?.powerState) {
        window.setTimeout(() => void loadPower(), 600);
      }
    } catch (err) {
      toast(err instanceof Error ? err.message : '切换 P8 失败', 'error');
    } finally {
      setP8Busy(false);
    }
  };

  const handleCopy = async (txt: string, label: string) => {
    const ok = await copyText(txt);
    toast(ok ? `已复制${label}` : '复制失败，请手动选中文本', ok ? 'ok' : 'warn');
  };

  return (
    <div
      data-testid="monitor-view"
      style={{
        display: 'flex',
        flexDirection: 'column',
        minHeight: '100%',
        minWidth: 0,
        width: '100%',
        overflowX: 'clip',
      }}
    >
      {/* 1. Single 40px Zero-Duplication Monitor Ribbon */}
      <div className="monitor-ribbon" data-testid="monitor-ribbon">
        {/* Left: Window selector & Pause/Resume */}
        <div className="monitor-ribbon-group">
          <div className="seg-tabs" role="tablist" aria-label="监控时间窗口">
            {WINDOW_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                className={`seg-tab${win === opt.value ? ' active' : ''}`}
                data-testid={`monitor-win-${opt.value}`}
                onClick={() => setWin(opt.value)}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            className={`btn btn-xs${paused ? ' btn-primary' : ''}`}
            data-testid="monitor-pause-btn"
            onClick={handleTogglePause}
          >
            {paused ? <Play size={12} /> : <Pause size={12} />}
            {paused ? '恢复' : '暂停'}
          </button>
        </div>

        {/* Center: Hairline-separated micro-stats (zero boxes, zero Topbar duplicates) */}
        <div className="monitor-ribbon-metrics">
          <span className="monitor-ribbon-stat">
            <span>KV</span>
            <span className="monitor-ribbon-val mono tnum">
              {kvUsagePct !== null ? `${kvUsagePct.toFixed(1)}%` : '—'}
            </span>
          </span>
          <span className="monitor-ribbon-sep" aria-hidden="true" />
          <span className="monitor-ribbon-stat">
            <span>命中</span>
            <span className="monitor-ribbon-val mono tnum">
              {displayPrefixHitPct !== null
                ? `${displayPrefixHitPct.toFixed(1)}%${prefixIsCumulative ? ' (累计)' : ''}`
                : '—'}
            </span>
          </span>
          <span className="monitor-ribbon-sep" aria-hidden="true" />
          <span className="monitor-ribbon-stat">
            <span>并发</span>
            <span className="monitor-ribbon-val mono tnum">
              {Math.round(runningCount)}/{Math.round(waitingCount)}
            </span>
            {preemptions > 0 && (
              <span className="chip chip-warn mono" style={{ height: 18, padding: '0 5px', fontSize: 'var(--text-xs)' }}>
                抢占 {Math.round(preemptions)}
              </span>
            )}
          </span>
          <span className="monitor-ribbon-sep" aria-hidden="true" />
          <span className="monitor-ribbon-stat">
            <span>TTFT</span>
            <span className="monitor-ribbon-val mono tnum">{ttftP50Text}</span>
          </span>
          {hostRamGiB !== null && (
            <>
              <span className="monitor-ribbon-sep" aria-hidden="true" />
              <span className="monitor-ribbon-stat">
                <span>RAM</span>
                <span className="monitor-ribbon-val mono tnum">
                  {usedRamGiB !== null
                    ? `已用 ${usedRamGiB.toFixed(1)}/${hostRamGiB.toFixed(0)}G`
                    : `${hostRamGiB.toFixed(0)}G`}
                </span>
              </span>
            </>
          )}
        </div>

        {/* Right: Status chip, P8 countdown, dismissible reset pill, P8 & Diagnostics actions */}
        <div className="monitor-ribbon-group">
          <span
            className={`chip mono tnum ${paused ? 'chip-warn' : isFresh ? 'chip-ok' : 'chip-danger'}`}
            style={{ height: 22 }}
            title={!isFresh ? '遥测数据已超过阈值未更新，请检查推理引擎状态或网络连通性。' : undefined}
          >
            <Activity size={11} />
            {paused
              ? '已暂停'
              : `${isFresh ? '在线' : '过期'}${coverageSecs !== null && coverageSecs > 0 ? ` · ${Math.round(coverageSecs)}s` : ''}`}
          </span>

          {!allP8 && pstateCountdown !== null && pstateCountdown > 0 && (
            <span className="chip chip-accent mono tnum" style={{ height: 22 }}>
              <Zap size={11} />
              {Math.ceil(pstateCountdown)}s→P8
            </span>
          )}

          {showResetPill && counterResetAt !== null && (
            <span
              className="monitor-reset-pill"
              title={`检测到引擎重启或计数器重置（${fmtTimestamp(counterResetAt)}），速率曲线已自动断点隔离`}
            >
              <span className="mono">已重置 {fmtTimestamp(counterResetAt)}</span>
              <button
                type="button"
                aria-label="关闭重置提示"
                onClick={() => setDismissedResetAt(counterResetAt)}
                style={{
                  background: 'none',
                  border: 'none',
                  color: 'inherit',
                  padding: '0 2px',
                  cursor: 'pointer',
                  lineHeight: 1,
                  fontSize: '13px',
                  display: 'inline-flex',
                  alignItems: 'center',
                }}
              >
                ×
              </button>
            </span>
          )}

          {isAdmin && (
            <>
              <button
                type="button"
                className="btn btn-icon xs monitor-p8-icon-btn"
                disabled={p8Busy}
                onClick={() => void handleForceP8()}
                title="立即进入 P8 低功耗"
                aria-label="立即进入 P8 低功耗"
                data-testid="monitor-p8-btn"
              >
                <Zap size={14} />
              </button>
              <button
                type="button"
                className="btn btn-xs"
                data-testid="diagnostics-drawer-btn"
                onClick={() => openDiagnostics('logs')}
                title={hasDebugOverrides ? '打开诊断抽屉（当前存在调试覆盖参数）' : '打开诊断与日志抽屉'}
              >
                <Terminal size={12} />
                诊断 ▸
                {hasDebugOverrides && (
                  <span
                    aria-label="调试覆盖已启用"
                    style={{
                      width: 6,
                      height: 6,
                      borderRadius: '50%',
                      background: 'var(--warn)',
                      display: 'inline-block',
                      flexShrink: 0,
                    }}
                  />
                )}
              </button>
            </>
          )}
        </div>
      </div>

      {/* 2. Compact GPU Card Grid */}
      <GpuCardGrid
        gpus={gpus}
        historyMap={sparkMap}
        pcieSampling={pcieSampling}
      />

      {/* 3. Symmetric 2x2 Chart Grid (Row 1: Throughput + KV/Concurrency, Row 2: Latency Trend/Dist + Token Length Dist) */}
      <div className="chart-grid" data-testid="monitor-charts" style={{ minWidth: 0 }}>
        <DualAxisThroughputChart
          points={unifiedSeries}
          prefillAvg={prefillAvg}
          prefillPeak={prefillPeak}
          decodeAvg={decodeAvg}
          decodePeak={decodePeak}
          decodePerReq={singleDecode}
          prefillStages={prefillStages}
          onOpenPrefillDiagnostics={() => openDiagnostics('prefill')}
        />
        <DualAxisKvQueueChart points={unifiedSeries} />
        <UnifiedLatencyDistChart
          histograms={latencyHists}
          points={unifiedSeries}
          unitMode={distUnit}
          activeRunning={runningCount}
        />
        <UnifiedLengthDistChart
          histograms={lengthHists}
          unitMode={distUnit}
          onUnitModeChange={setDistUnit}
        />
      </div>

      {/* 4. Dedicated Single-Row Speculative Decoding Section (Trend 1.35fr | Effect 1fr) */}
      {showSpec && (
        <div className="spec-decode-row" data-testid="monitor-spec-row">
          <DualAxisSpecTrendChart points={unifiedSeries} />
          <SpecDecodeEffectCard
            acceptPct={specAcceptPct}
            meanLen={specMeanLen}
            acceptedTokens={specAcceptedTok}
            proposedTokens={specProposedTok}
            verifyRounds={specDrafts}
            positions={specPositions}
          />
        </div>
      )}

      {/* 5. Clean Bottom Cache & Cumulative Totals Strip */}
      <CacheEngineStrip
        kvCapRaw={kvCapRaw}
        l2Raw={l2Raw}
        cpuOffRaw={cpuOffRaw}
        ssdRaw={ssdRaw}
        dpSharingRaw={dpSharingRaw}
        totalsRaw={totalsRaw}
        rtCfgInfo={rtCfgInfo}
        kvUsagePct={kvUsagePct}
        totalKvTokens={totalKvTokens}
        usedBlocks={usedBlocks}
        totalBlocks={totalBlocks}
        devCachedTok={devCachedTok}
        hostCachedTok={hostCachedTok}
        prefixHitPct={displayPrefixHitPct}
        cachedIsCumulative={prefixIsCumulative}
        specActive={showSpec}
      />

      {/* 6. Slide-Over 6-Tab Diagnostics Drawer */}
      <DiagnosticsDrawer
        open={diagOpen}
        isAdmin={isAdmin}
        tab={diagTab}
        onTabChange={setDiagTab}
        onClose={() => setDiagOpen(false)}
        busy={diagBusy}
        onRefresh={(t) => void refreshDiagnostics(t)}
        logText={logText}
        logAutoScroll={logAutoScroll}
        onToggleLogAutoScroll={setLogAutoScroll}
        onClearLogs={() => setLogText('')}
        doctorRes={doctorRes}
        planRes={planRes}
        p2pSnap={p2pSnap}
        effConfig={effConfig}
        previewCmd={previewCmd}
        rtCfgInfo={rtCfgInfo}
        runtimeFingerprint={runtime?.configFingerprint}
        hasDebugOverrides={hasDebugOverrides}
        prefillStages={prefillStages}
        onCopy={(txt, label) => void handleCopy(txt, label)}
      />
    </div>
  );
};

export default MonitorView;
