import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ChevronDown, ChevronRight } from 'lucide-react';
import type { PrefillStageTelemetry } from '../api/types';
import { PrefillStageMicroBar } from './monitor/PrefillStagePanel';

export interface UnifiedSeriesPoint {
  ts: number;
  prefill: number | null;
  decode: number | null;
  kvPct: number | null;
  prefixHitPct: number | null;
  running: number | null;
  waiting: number | null;
  specAcceptPct?: number | null;
  specAcceptLen?: number | null;
  ttftP50Ms?: number | null;
  itlP50Ms?: number | null;
  e2eP50Ms?: number | null;
  gap: boolean;
}

export interface UnifiedBucket {
  le: string;
  lower?: number;
  upper?: number | null;
  count: number;
  pct: number;
}

export interface UnifiedHistogram {
  key: string;
  label: string;
  unit: string;
  count: number;
  sum: number | null;
  mean: number | null;
  p50: number | null;
  p90: number | null;
  p99: number | null;
  p50Overflow?: boolean;
  p90Overflow?: boolean;
  p99Overflow?: boolean;
  buckets: UnifiedBucket[];
}

export interface SparkPoint {
  ts: number;
  utilPct: number | null;
  vramPct?: number | null;
  tempC?: number | null;
}

export interface SpecPosBar {
  position: number;
  count: number;
  proposed?: number;
  ratePct: number | null;
}

// ============================================================================
// Formatting helpers (pure, null-safe)
// ============================================================================

export function fmtRateKbps(kbps: number | null | undefined): string {
  if (kbps === null || kbps === undefined || !Number.isFinite(kbps)) return '—';
  const bps = kbps * 1024;
  if (bps < 1024) return `${Math.max(0, Math.round(bps))} B/s`;
  if (kbps < 1024) return `${kbps.toFixed(kbps >= 100 ? 0 : 1)} KB/s`;
  if (kbps < 1024 * 1024) return `${(kbps / 1024).toFixed(1)} MB/s`;
  return `${(kbps / (1024 * 1024)).toFixed(2)} GB/s`;
}

export function fmtBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes)) return '—';
  if (bytes < 1024) return `${Math.max(0, Math.round(bytes))} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KiB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
  if (bytes < 1024 ** 4) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
  return `${(bytes / 1024 ** 4).toFixed(2)} TiB`;
}

export function fmtBps(bps: number | null | undefined): string {
  if (bps === null || bps === undefined || !Number.isFinite(bps)) return '—';
  return `${fmtBytes(bps)}/s`;
}

export function fmtCompactNum(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return '—';
  const abs = Math.abs(n);
  if (abs >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (abs >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (abs >= 1e3) return `${(n / 1e3).toFixed(abs >= 1e4 ? 1 : 2)}k`;
  return Number.isInteger(n) ? String(n) : n.toFixed(1);
}

export function fmtClock(tsMs: number): string {
  if (!Number.isFinite(tsMs) || tsMs <= 0) return '—';
  const ms = tsMs < 1e12 ? tsMs * 1000 : tsMs;
  const d = new Date(ms);
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  const ss = String(d.getSeconds()).padStart(2, '0');
  return `${hh}:${mm}:${ss}`;
}

export function fmtHistVal(v: number | null | undefined, unit: string): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  if (unit === 's') {
    if (v === 0) return '0 ms';
    if (v < 1) return `${(v * 1000).toFixed(v < 0.01 ? 1 : 0)} ms`;
    return `${v.toFixed(v >= 10 ? 1 : 2)} s`;
  }
  if (unit === 'ms') {
    if (v >= 1000) return `${(v / 1000).toFixed(2)} s`;
    return `${v.toFixed(v >= 100 ? 0 : 1)} ms`;
  }
  return fmtCompactNum(v);
}

export function fmtDurationSecs(secs: number | null | undefined): string {
  if (secs === null || secs === undefined || !Number.isFinite(secs)) return '—';
  if (secs < 1) return `${Math.round(secs * 1000)} ms`;
  if (secs < 60) return `${secs.toFixed(secs >= 10 ? 1 : 2)} s`;
  const m = Math.floor(secs / 60);
  const rem = Math.round(secs - m * 60);
  return `${m}m ${rem}s`;
}

function niceMax(raw: number, minMax = 10): number {
  const safe = Math.max(raw, minMax);
  if (!Number.isFinite(safe) || safe <= 0) return minMax;
  const exp = Math.floor(Math.log10(safe));
  const frac = safe / 10 ** exp;
  let nice = 10;
  if (frac <= 1) nice = 1;
  else if (frac <= 2) nice = 2;
  else if (frac <= 2.5) nice = 2.5;
  else if (frac <= 5) nice = 5;
  return nice * 10 ** exp;
}

function niceIntMax(raw: number, minMax = 4): number {
  const safe = Math.max(Math.ceil(raw), minMax);
  if (safe <= 4) return 4;
  if (safe <= 8) return 8;
  return Math.ceil(safe / 4) * 4;
}

function buildSvgPath(
  points: UnifiedSeriesPoint[],
  getVal: (p: UnifiedSeriesPoint) => number | null,
  xOf: (i: number) => number,
  yOf: (v: number) => number,
): string {
  let d = '';
  let pen = false;
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    const v = p.gap ? null : getVal(p);
    if (v === null || !Number.isFinite(v)) {
      pen = false;
      continue;
    }
    const x = xOf(i).toFixed(1);
    const y = yOf(v).toFixed(1);
    d += pen ? ` L ${x} ${y}` : `M ${x} ${y}`;
    pen = true;
  }
  return d;
}

function buildAreaPath(
  points: UnifiedSeriesPoint[],
  getVal: (p: UnifiedSeriesPoint) => number | null,
  xOf: (i: number) => number,
  yOf: (v: number) => number,
  baseY: number,
): string {
  const segments: string[] = [];
  let cur: Array<[number, number]> = [];
  const flush = () => {
    if (cur.length < 2) {
      cur = [];
      return;
    }
    const firstX = cur[0][0].toFixed(1);
    const lastX = cur[cur.length - 1][0].toFixed(1);
    const line = cur.map(([x, y], idx) => `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`).join(' ');
    segments.push(`${line} L ${lastX} ${baseY.toFixed(1)} L ${firstX} ${baseY.toFixed(1)} Z`);
    cur = [];
  };
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    const v = p.gap ? null : getVal(p);
    if (v === null || !Number.isFinite(v)) {
      flush();
      continue;
    }
    cur.push([xOf(i), yOf(v)]);
  }
  flush();
  return segments.join(' ');
}

function buildConnectedSparsePath(
  points: UnifiedSeriesPoint[],
  getVal: (p: UnifiedSeriesPoint) => number | null | undefined,
  xOf: (i: number) => number,
  yOf: (v: number) => number,
): string {
  let d = '';
  let pen = false;
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    if (p.gap) {
      pen = false;
      continue;
    }
    const v = getVal(p);
    if (v === null || v === undefined || !Number.isFinite(v)) {
      continue;
    }
    const x = xOf(i).toFixed(1);
    const y = yOf(v).toFixed(1);
    d += pen ? ` L ${x} ${y}` : `M ${x} ${y}`;
    pen = true;
  }
  return d;
}

function buildSparseAreaPath(
  points: UnifiedSeriesPoint[],
  getVal: (p: UnifiedSeriesPoint) => number | null | undefined,
  xOf: (i: number) => number,
  yOf: (v: number) => number,
  baseY: number,
): string {
  const segments: string[] = [];
  let cur: Array<[number, number]> = [];
  const flush = () => {
    if (cur.length < 2) {
      cur = [];
      return;
    }
    const firstX = cur[0][0].toFixed(1);
    const lastX = cur[cur.length - 1][0].toFixed(1);
    const line = cur.map(([x, y], idx) => `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`).join(' ');
    segments.push(`${line} L ${lastX} ${baseY.toFixed(1)} L ${firstX} ${baseY.toFixed(1)} Z`);
    cur = [];
  };
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    if (p.gap) {
      flush();
      continue;
    }
    const v = getVal(p);
    if (v === null || v === undefined || !Number.isFinite(v)) {
      continue;
    }
    cur.push([xOf(i), yOf(v)]);
  }
  flush();
  return segments.join(' ');
}

function fmtMsTick(v: number): string {
  if (!Number.isFinite(v) || v < 0) return '—';
  if (v === 0) return '0';
  if (v >= 1000) {
    const s = v / 1000;
    return `${s % 1 === 0 ? s.toFixed(0) : s.toFixed(1)}s`;
  }
  if (v >= 10) return `${Math.round(v)}ms`;
  return `${v.toFixed(1)}ms`;
}

function useChartHover(points: UnifiedSeriesPoint[], plotLeft: number, plotW: number, svgW: number) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const onMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (points.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    const svgX = ((e.clientX - rect.left) / rect.width) * svgW;
    const rel = Math.min(1, Math.max(0, (svgX - plotLeft) / plotW));
    const idx = points.length === 1 ? 0 : Math.round(rel * (points.length - 1));
    setHoverIdx(idx);
  };
  const onMouseLeave = () => setHoverIdx(null);
  return { hoverIdx, onMouseMove, onMouseLeave };
}

const LegendSwatch: React.FC<{ color: string; dashed?: boolean; label: string; textColor?: string }> = ({
  color,
  dashed = false,
  label,
  textColor,
}) => (
  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5, color: textColor || color }}>
    <svg width="16" height="8" viewBox="0 0 16 8" aria-hidden="true" style={{ flexShrink: 0 }}>
      <line
        x1="1"
        y1="4"
        x2="15"
        y2="4"
        stroke={color}
        strokeWidth="2.2"
        strokeLinecap="round"
        strokeDasharray={dashed ? '4 2.5' : undefined}
      />
    </svg>
    <span>{label}</span>
  </span>
);

// ============================================================================
// Chart 1: Dual-Axis Prefill & Decode Throughput
// ============================================================================

export interface DualAxisThroughputChartProps {
  points: UnifiedSeriesPoint[];
  prefillAvg?: number | null;
  prefillPeak?: number | null;
  decodeAvg?: number | null;
  decodePeak?: number | null;
  decodePerReq?: number | null;
  prefillStages?: PrefillStageTelemetry | null;
  onOpenPrefillDiagnostics?: () => void;
}

export const DualAxisThroughputChart: React.FC<DualAxisThroughputChartProps> = ({
  points,
  prefillAvg,
  prefillPeak,
  decodeAvg,
  decodePeak,
  decodePerReq,
  prefillStages,
  onOpenPrefillDiagnostics,
}) => {
  const W = 620;
  const H = 224;
  const padL = 54;
  const padR = 50;
  const padT = 16;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const baseY = padT + plotH;

  const { leftMax, rightMax } = useMemo(() => {
    const prefVals = points.filter((p) => !p.gap && p.prefill !== null).map((p) => p.prefill as number);
    const decVals = points.filter((p) => !p.gap && p.decode !== null).map((p) => p.decode as number);
    const pm = prefVals.length ? Math.max(...prefVals) : 100;
    const dm = decVals.length ? Math.max(...decVals) : 50;
    return {
      leftMax: niceMax(pm * 1.12, 100),
      rightMax: niceMax(dm * 1.15, 20),
    };
  }, [points]);

  const xOf = (i: number) => (points.length <= 1 ? padL + plotW / 2 : padL + (i / (points.length - 1)) * plotW);
  const yLeft = (v: number) => baseY - Math.min(1, Math.max(0, v / leftMax)) * plotH;
  const yRight = (v: number) => baseY - Math.min(1, Math.max(0, v / rightMax)) * plotH;

  const { hoverIdx, onMouseMove, onMouseLeave } = useChartHover(points, padL, plotW, W);
  const hoverPt = hoverIdx !== null ? points[hoverIdx] : null;
  const hoverX = hoverIdx !== null ? xOf(hoverIdx) : 0;

  const latestPt = [...points].reverse().find((p) => !p.gap) ?? null;
  const livePrefill =
    latestPt && latestPt.prefill !== null && Number.isFinite(latestPt.prefill) && latestPt.prefill > 0
      ? latestPt.prefill
      : null;
  const liveDecode =
    latestPt && latestPt.decode !== null && Number.isFinite(latestPt.decode) && latestPt.decode > 0
      ? latestPt.decode
      : null;
  const recentPrefill =
    livePrefill ??
    ([...points].reverse().find((p) => !p.gap && p.prefill !== null && Number.isFinite(p.prefill) && p.prefill > 0)
      ?.prefill ??
      null);
  const recentDecode =
    liveDecode ??
    ([...points].reverse().find((p) => !p.gap && p.decode !== null && Number.isFinite(p.decode) && p.decode > 0)
      ?.decode ??
      null);
  const currentDecodeForPerReq = liveDecode ?? recentDecode;

  const activePrefillVals = points
    .filter((p) => !p.gap && p.prefill !== null && Number.isFinite(p.prefill) && p.prefill > 0)
    .map((p) => p.prefill as number);
  const activeDecodeVals = points
    .filter((p) => !p.gap && p.decode !== null && Number.isFinite(p.decode) && p.decode > 0)
    .map((p) => p.decode as number);

  const effPrefillAvg =
    prefillAvg !== undefined
      ? prefillAvg
      : activePrefillVals.length > 0
        ? activePrefillVals.reduce((a, b) => a + b, 0) / activePrefillVals.length
        : null;
  const effPrefillPeak =
    prefillPeak !== undefined
      ? prefillPeak
      : activePrefillVals.length > 0
        ? Math.max(...activePrefillVals)
        : null;
  const effDecodeAvg =
    decodeAvg !== undefined
      ? decodeAvg
      : activeDecodeVals.length > 0
        ? activeDecodeVals.reduce((a, b) => a + b, 0) / activeDecodeVals.length
        : null;
  const effDecodePeak =
    decodePeak !== undefined
      ? decodePeak
      : activeDecodeVals.length > 0
        ? Math.max(...activeDecodeVals)
        : null;
  const effDecodePerReq =
    decodePerReq !== undefined
      ? decodePerReq
      : currentDecodeForPerReq !== null &&
          latestPt?.running !== null &&
          latestPt?.running !== undefined &&
          latestPt.running > 0
        ? currentDecodeForPerReq / latestPt.running
        : null;

  const isLiveNow = Boolean(
    latestPt &&
      ((latestPt.prefill !== null && latestPt.prefill > 0) ||
        (latestPt.decode !== null && latestPt.decode > 0) ||
        (latestPt.running !== null && latestPt.running > 0)),
  );
  const hasAnyActivity = activePrefillVals.length > 0 || activeDecodeVals.length > 0;
  const statusPill = isLiveNow
    ? { label: '实时', cls: 'chip-ok' }
    : hasAnyActivity
      ? { label: '近期', cls: 'chip-accent' }
      : { label: '空闲', cls: '' };

  const fmtInt = (v: number | null | undefined) => (v !== null && v !== undefined && Number.isFinite(v) ? String(Math.round(v)) : '—');
  const fmtOne = (v: number | null | undefined) => (v !== null && v !== undefined && Number.isFinite(v) ? v.toFixed(1) : '—');

  const yTicks = [0, 0.25, 0.5, 0.75, 1];
  const xTickIndices = useMemo(() => {
    if (points.length === 0) return [];
    if (points.length <= 4) return points.map((_, i) => i);
    return [0, Math.floor((points.length - 1) / 3), Math.floor(((points.length - 1) * 2) / 3), points.length - 1];
  }, [points]);

  const prefillLine = buildSvgPath(points, (p) => p.prefill, xOf, yLeft);
  const prefillArea = buildAreaPath(points, (p) => p.prefill, xOf, yLeft, baseY);
  const decodeLine = buildSvgPath(points, (p) => p.decode, xOf, yRight);

  const isolatedPrefillIndices = useMemo(() => {
    const out: number[] = [];
    for (let i = 0; i < points.length; i += 1) {
      const p = points[i];
      if (p.gap || p.prefill === null || !Number.isFinite(p.prefill)) continue;
      const prevHas =
        i > 0 && !points[i - 1].gap && points[i - 1].prefill !== null && Number.isFinite(points[i - 1].prefill);
      const nextHas =
        i + 1 < points.length &&
        !points[i + 1].gap &&
        points[i + 1].prefill !== null &&
        Number.isFinite(points[i + 1].prefill);
      if (!prevHas && !nextHas) out.push(i);
    }
    return out;
  }, [points]);

  const isolatedDecodeIndices = useMemo(() => {
    const out: number[] = [];
    for (let i = 0; i < points.length; i += 1) {
      const p = points[i];
      if (p.gap || p.decode === null || !Number.isFinite(p.decode)) continue;
      const prevHas =
        i > 0 && !points[i - 1].gap && points[i - 1].decode !== null && Number.isFinite(points[i - 1].decode);
      const nextHas =
        i + 1 < points.length &&
        !points[i + 1].gap &&
        points[i + 1].decode !== null &&
        Number.isFinite(points[i + 1].decode);
      if (!prevHas && !nextHas) out.push(i);
    }
    return out;
  }, [points]);

  const prefillHeadLabel =
    livePrefill !== null
      ? `Prefill 实时 ${fmtInt(livePrefill)}`
      : recentPrefill !== null
        ? `Prefill 近期 ${fmtInt(recentPrefill)}`
        : 'Prefill 实时 —';
  const decodeHeadLabel =
    liveDecode !== null
      ? `Decode 实时 ${fmtOne(liveDecode)}`
      : recentDecode !== null
        ? `Decode 近期 ${fmtOne(recentDecode)}`
        : 'Decode 实时 —';

  return (
    <div className="chart-card" data-testid="chart-throughput">
      <div className="chart-card-head">
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
          <span className="chart-card-title">Prefill 与 Decode 双轴吞吐</span>
          <span className={`chip mono ${statusPill.cls}`} style={{ height: 20, padding: '0 7px' }}>
            {statusPill.label}
          </span>
        </span>
        <div className="chart-card-legend mono" style={{ flexWrap: 'wrap', rowGap: 4 }}>
          <LegendSwatch
            color="var(--accent)"
            textColor="var(--accent-text)"
            label={`${prefillHeadLabel} / 均 ${fmtInt(effPrefillAvg)} / 峰 ${fmtInt(effPrefillPeak)} tok/s`}
          />
          <LegendSwatch
            color="var(--ok)"
            label={`${decodeHeadLabel} / 单路 ${fmtOne(effDecodePerReq)} / 均 ${fmtOne(effDecodeAvg)} tok/s`}
          />
        </div>
      </div>
      <div className="chart-card-body">
        {points.length < 2 ? (
          <div
            style={{
              height: 210,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: 'var(--text-muted)',
              fontSize: 'var(--text-sm)',
            }}
          >
            正在收集吞吐采样点（至少需要 2 个点）…
          </div>
        ) : (
          <svg
            viewBox={`0 0 ${W} ${H}`}
            style={{ width: '100%', height: 216, display: 'block', cursor: 'crosshair' }}
            onMouseMove={onMouseMove}
            onMouseLeave={onMouseLeave}
          >
            <defs>
              <linearGradient id="sm75-prefill-fill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="var(--accent)" stopOpacity="0.22" />
                <stop offset="100%" stopColor="var(--accent)" stopOpacity="0.01" />
              </linearGradient>
            </defs>

            {yTicks.map((ratio) => {
              const y = baseY - ratio * plotH;
              const lv = leftMax * ratio;
              const rv = rightMax * ratio;
              return (
                <g key={ratio}>
                  <line
                    x1={padL}
                    y1={y}
                    x2={padL + plotW}
                    y2={y}
                    stroke="var(--border-hairline)"
                    strokeWidth="1"
                    strokeDasharray={ratio === 0 ? undefined : '4 4'}
                  />
                  <text
                    x={padL - 7}
                    y={y + 4}
                    textAnchor="end"
                    fill="var(--accent-text)"
                    fontSize="12"
                    fontFamily="var(--font-mono)"
                  >
                    {fmtCompactNum(lv)}
                  </text>
                  <text
                    x={padL + plotW + 7}
                    y={y + 4}
                    textAnchor="start"
                    fill="var(--ok)"
                    fontSize="12"
                    fontFamily="var(--font-mono)"
                  >
                    {rv >= 100 ? Math.round(rv) : rv.toFixed(0)}
                  </text>
                </g>
              );
            })}

            {xTickIndices.map((idx) => (
              <text
                key={idx}
                x={xOf(idx)}
                y={H - 8}
                textAnchor={idx === 0 ? 'start' : idx === points.length - 1 ? 'end' : 'middle'}
                fill="var(--text-muted)"
                fontSize="12"
                fontFamily="var(--font-mono)"
              >
                {fmtClock(points[idx].ts)}
              </text>
            ))}

            {prefillArea && <path d={prefillArea} fill="url(#sm75-prefill-fill)" />}
            {prefillLine && (
              <path d={prefillLine} fill="none" stroke="var(--accent)" strokeWidth="2" strokeLinejoin="round" />
            )}
            {isolatedPrefillIndices.map((idx) => {
              const cx = xOf(idx);
              const cy = yLeft(points[idx].prefill as number);
              return (
                <g key={`iso-p-${idx}`}>
                  <line
                    x1={cx}
                    y1={cy}
                    x2={cx}
                    y2={baseY}
                    stroke="var(--accent)"
                    strokeWidth="1.5"
                    strokeOpacity="0.45"
                    strokeDasharray="2 2"
                  />
                  <circle
                    cx={cx}
                    cy={cy}
                    r="3.5"
                    fill="var(--accent)"
                    stroke="var(--bg-surface)"
                    strokeWidth="1.5"
                  />
                </g>
              );
            })}
            {decodeLine && (
              <path d={decodeLine} fill="none" stroke="var(--ok)" strokeWidth="2" strokeLinejoin="round" />
            )}
            {isolatedDecodeIndices.map((idx) => {
              const cx = xOf(idx);
              const cy = yRight(points[idx].decode as number);
              return (
                <g key={`iso-d-${idx}`}>
                  <line
                    x1={cx}
                    y1={cy}
                    x2={cx}
                    y2={baseY}
                    stroke="var(--ok)"
                    strokeWidth="1.5"
                    strokeOpacity="0.4"
                    strokeDasharray="2 2"
                  />
                  <circle
                    cx={cx}
                    cy={cy}
                    r="3.5"
                    fill="var(--ok)"
                    stroke="var(--bg-surface)"
                    strokeWidth="1.5"
                  />
                </g>
              );
            })}

            {hoverPt && (
              <g>
                <line
                  x1={hoverX}
                  y1={padT}
                  x2={hoverX}
                  y2={baseY}
                  stroke="var(--text-muted)"
                  strokeWidth="1"
                  strokeDasharray="3 3"
                />
                {hoverPt.prefill !== null && !hoverPt.gap && (
                  <circle cx={hoverX} cy={yLeft(hoverPt.prefill)} r="4" fill="var(--accent)" stroke="var(--bg-surface)" strokeWidth="1.5" />
                )}
                {hoverPt.decode !== null && !hoverPt.gap && (
                  <circle cx={hoverX} cy={yRight(hoverPt.decode)} r="4" fill="var(--ok)" stroke="var(--bg-surface)" strokeWidth="1.5" />
                )}
              </g>
            )}
          </svg>
        )}

        {hoverPt && hoverIdx !== null && (
          <div
            style={{
              position: 'absolute',
              top: 8,
              ...(hoverX / W > 0.62 ? { left: 60 } : { right: 56 }),
              pointerEvents: 'none',
              background: 'var(--bg-elevated)',
              border: '1px solid var(--border-strong)',
              borderRadius: 'var(--r-sm)',
              boxShadow: 'var(--shadow-popover)',
              padding: '8px 11px',
              fontSize: 'var(--text-xs)',
              fontFamily: 'var(--font-mono)',
              display: 'flex',
              flexDirection: 'column',
              gap: 3,
              zIndex: 5,
            }}
          >
            <div style={{ color: 'var(--text-secondary)', marginBottom: 2 }}>{fmtClock(hoverPt.ts)}</div>
            <div style={{ color: 'var(--accent-text)' }}>
              Prefill: {hoverPt.prefill !== null && !hoverPt.gap ? `${hoverPt.prefill.toFixed(1)} tok/s` : '—'}
            </div>
            <div style={{ color: 'var(--ok)' }}>
              Decode: {hoverPt.decode !== null && !hoverPt.gap ? `${hoverPt.decode.toFixed(2)} tok/s` : '—'}
              {effDecodePeak !== null && effDecodePeak !== undefined ? ` (峰 ${effDecodePeak.toFixed(1)})` : ''}
            </div>
          </div>
        )}
      </div>
      {prefillStages &&
        typeof prefillStages.lastStepTotalMs === 'number' &&
        prefillStages.lastStepTotalMs > 0 && (
          <div className="chart-prefill-microbar-wrap">
            <PrefillStageMicroBar
              prefillStages={prefillStages}
              onOpenDetail={onOpenPrefillDiagnostics}
            />
          </div>
        )}
    </div>
  );
};

// ============================================================================
// Chart 2: Dual-Axis KV %, Prefix Hit % & Running/Waiting Concurrency
// ============================================================================

export const DualAxisKvQueueChart: React.FC<{ points: UnifiedSeriesPoint[] }> = ({ points }) => {
  const W = 620;
  const H = 224;
  const padL = 48;
  const padR = 40;
  const padT = 16;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const baseY = padT + plotH;

  const rightMax = useMemo(() => {
    const vals = points
      .filter((p) => !p.gap)
      .flatMap((p) => [p.running ?? 0, p.waiting ?? 0]);
    const mx = vals.length ? Math.max(...vals) : 4;
    return niceIntMax(mx, 4);
  }, [points]);

  const xOf = (i: number) => (points.length <= 1 ? padL + plotW / 2 : padL + (i / (points.length - 1)) * plotW);
  const yPct = (v: number) => baseY - Math.min(1, Math.max(0, v / 100)) * plotH;
  const yConc = (v: number) => baseY - Math.min(1, Math.max(0, v / rightMax)) * plotH;

  const { hoverIdx, onMouseMove, onMouseLeave } = useChartHover(points, padL, plotW, W);
  const hoverPt = hoverIdx !== null ? points[hoverIdx] : null;
  const hoverX = hoverIdx !== null ? xOf(hoverIdx) : 0;

  const yTicks = [0, 0.25, 0.5, 0.75, 1];
  const xTickIndices = useMemo(() => {
    if (points.length === 0) return [];
    if (points.length <= 4) return points.map((_, i) => i);
    return [0, Math.floor((points.length - 1) / 3), Math.floor(((points.length - 1) * 2) / 3), points.length - 1];
  }, [points]);

  const kvLine = buildSvgPath(points, (p) => p.kvPct, xOf, yPct);
  const hitLine = buildSvgPath(points, (p) => p.prefixHitPct, xOf, yPct);
  const runLine = buildSvgPath(points, (p) => p.running, xOf, yConc);
  const waitLine = buildSvgPath(points, (p) => p.waiting, xOf, yConc);

  return (
    <div className="chart-card" data-testid="chart-kv-queue">
      <div className="chart-card-head">
        <span className="chart-card-title">KV 占用 · 前缀命中与并发队列</span>
        <div className="chart-card-legend mono">
          <LegendSwatch color="var(--warn)" label="KV%" />
          <LegendSwatch color="var(--ok)" label="命中%" />
          <LegendSwatch color="var(--accent)" textColor="var(--accent-text)" dashed label="运行" />
          <LegendSwatch color="var(--danger)" label="排队" />
        </div>
      </div>
      <div className="chart-card-body">
        {points.length < 2 ? (
          <div
            style={{
              height: 210,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: 'var(--text-muted)',
              fontSize: 'var(--text-sm)',
            }}
          >
            正在收集 KV 与并发队列采样点…
          </div>
        ) : (
          <svg
            viewBox={`0 0 ${W} ${H}`}
            style={{ width: '100%', height: 216, display: 'block', cursor: 'crosshair' }}
            onMouseMove={onMouseMove}
            onMouseLeave={onMouseLeave}
          >
            {yTicks.map((ratio) => {
              const y = baseY - ratio * plotH;
              return (
                <g key={ratio}>
                  <line
                    x1={padL}
                    y1={y}
                    x2={padL + plotW}
                    y2={y}
                    stroke="var(--border-hairline)"
                    strokeWidth="1"
                    strokeDasharray={ratio === 0 ? undefined : '4 4'}
                  />
                  <text
                    x={padL - 7}
                    y={y + 4}
                    textAnchor="end"
                    fill="var(--text-secondary)"
                    fontSize="12"
                    fontFamily="var(--font-mono)"
                  >
                    {Math.round(ratio * 100)}%
                  </text>
                  <text
                    x={padL + plotW + 7}
                    y={y + 4}
                    textAnchor="start"
                    fill="var(--text-muted)"
                    fontSize="12"
                    fontFamily="var(--font-mono)"
                  >
                    {Math.round(ratio * rightMax)}
                  </text>
                </g>
              );
            })}

            {xTickIndices.map((idx) => (
              <text
                key={idx}
                x={xOf(idx)}
                y={H - 8}
                textAnchor={idx === 0 ? 'start' : idx === points.length - 1 ? 'end' : 'middle'}
                fill="var(--text-muted)"
                fontSize="12"
                fontFamily="var(--font-mono)"
              >
                {fmtClock(points[idx].ts)}
              </text>
            ))}

            {kvLine && <path d={kvLine} fill="none" stroke="var(--warn)" strokeWidth="2" strokeLinejoin="round" />}
            {hitLine && <path d={hitLine} fill="none" stroke="var(--ok)" strokeWidth="1.9" strokeLinejoin="round" />}
            {runLine && (
              <path
                d={runLine}
                fill="none"
                stroke="var(--accent)"
                strokeWidth="1.7"
                strokeDasharray="5 3"
                strokeLinejoin="round"
              />
            )}
            {waitLine && (
              <path
                d={waitLine}
                fill="none"
                stroke="var(--danger)"
                strokeWidth="1.7"
                strokeLinejoin="round"
              />
            )}

            {hoverPt && (
              <g>
                <line
                  x1={hoverX}
                  y1={padT}
                  x2={hoverX}
                  y2={baseY}
                  stroke="var(--text-muted)"
                  strokeWidth="1"
                  strokeDasharray="3 3"
                />
                {hoverPt.kvPct !== null && !hoverPt.gap && (
                  <circle cx={hoverX} cy={yPct(hoverPt.kvPct)} r="3.5" fill="var(--warn)" stroke="var(--bg-surface)" strokeWidth="1.5" />
                )}
                {hoverPt.prefixHitPct !== null && !hoverPt.gap && (
                  <circle cx={hoverX} cy={yPct(hoverPt.prefixHitPct)} r="3.5" fill="var(--ok)" stroke="var(--bg-surface)" strokeWidth="1.5" />
                )}
                {hoverPt.running !== null && !hoverPt.gap && (
                  <circle cx={hoverX} cy={yConc(hoverPt.running)} r="3.5" fill="var(--accent)" stroke="var(--bg-surface)" strokeWidth="1.5" />
                )}
                {hoverPt.waiting !== null && !hoverPt.gap && (
                  <circle cx={hoverX} cy={yConc(hoverPt.waiting)} r="3.5" fill="var(--danger)" stroke="var(--bg-surface)" strokeWidth="1.5" />
                )}
              </g>
            )}
          </svg>
        )}

        {hoverPt && (
          <div
            style={{
              position: 'absolute',
              top: 8,
              ...(hoverX / W > 0.62 ? { left: 54 } : { right: 46 }),
              pointerEvents: 'none',
              background: 'var(--bg-elevated)',
              border: '1px solid var(--border-strong)',
              borderRadius: 'var(--r-sm)',
              boxShadow: 'var(--shadow-popover)',
              padding: '8px 11px',
              fontSize: 'var(--text-xs)',
              fontFamily: 'var(--font-mono)',
              display: 'flex',
              flexDirection: 'column',
              gap: 3,
              zIndex: 5,
            }}
          >
            <div style={{ color: 'var(--text-secondary)', marginBottom: 2 }}>{fmtClock(hoverPt.ts)}</div>
            <div style={{ color: 'var(--warn)' }}>
              KV 占用: {hoverPt.kvPct !== null && !hoverPt.gap ? `${hoverPt.kvPct.toFixed(1)}%` : '—'}
            </div>
            <div style={{ color: 'var(--ok)' }}>
              前缀命中: {hoverPt.prefixHitPct !== null && !hoverPt.gap ? `${hoverPt.prefixHitPct.toFixed(1)}%` : '—'}
            </div>
            <div style={{ color: 'var(--accent-text)' }}>
              运行中: {hoverPt.running !== null && !hoverPt.gap ? Math.round(hoverPt.running) : '—'}
            </div>
            <div style={{ color: 'var(--danger)' }}>
              排队中: {hoverPt.waiting !== null && !hoverPt.gap ? Math.round(hoverPt.waiting) : '—'}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

// ============================================================================
// Chart 3: Dual-Axis Speculative Decoding Acceptance % & Mean Length Trend
// ============================================================================

export const DualAxisSpecTrendChart: React.FC<{ points: UnifiedSeriesPoint[] }> = ({ points }) => {
  const W = 720;
  const H = 196;
  const padL = 48;
  const padR = 46;
  const padT = 16;
  const padB = 28;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const baseY = padT + plotH;

  const rightMax = useMemo(() => {
    const lens = points
      .filter((p) => !p.gap && p.specAcceptLen !== null && p.specAcceptLen !== undefined)
      .map((p) => p.specAcceptLen as number);
    const mx = lens.length ? Math.max(...lens) : 4;
    return Math.max(2, Math.ceil(mx * 1.15));
  }, [points]);

  const xOf = (i: number) => (points.length <= 1 ? padL + plotW / 2 : padL + (i / (points.length - 1)) * plotW);
  const yPct = (v: number) => baseY - Math.min(1, Math.max(0, v / 100)) * plotH;
  const yLen = (v: number) => baseY - Math.min(1, Math.max(0, v / rightMax)) * plotH;

  const { hoverIdx, onMouseMove, onMouseLeave } = useChartHover(points, padL, plotW, W);
  const hoverPt = hoverIdx !== null ? points[hoverIdx] : null;
  const hoverX = hoverIdx !== null ? xOf(hoverIdx) : 0;

  const hasData = points.some(
    (p) => !p.gap && ((p.specAcceptPct ?? null) !== null || (p.specAcceptLen ?? null) !== null),
  );
  const latestPct = [...points].reverse().find((p) => !p.gap && (p.specAcceptPct ?? null) !== null)?.specAcceptPct ?? null;
  const latestLen = [...points].reverse().find((p) => !p.gap && (p.specAcceptLen ?? null) !== null)?.specAcceptLen ?? null;

  const yTicks = [0, 0.25, 0.5, 0.75, 1];
  const xTickIndices = useMemo(() => {
    if (points.length === 0) return [];
    if (points.length <= 4) return points.map((_, i) => i);
    return [0, Math.floor((points.length - 1) / 3), Math.floor(((points.length - 1) * 2) / 3), points.length - 1];
  }, [points]);

  const pctLine = buildSvgPath(points, (p) => p.specAcceptPct ?? null, xOf, yPct);
  const pctArea = buildAreaPath(points, (p) => p.specAcceptPct ?? null, xOf, yPct, baseY);
  const lenLine = buildSvgPath(points, (p) => p.specAcceptLen ?? null, xOf, yLen);

  return (
    <div className="chart-card" data-testid="chart-spec-trend">
      <div className="chart-card-head">
        <span className="chart-card-title">投机解码趋势</span>
        <div className="chart-card-legend mono">
          <LegendSwatch
            color="var(--accent)"
            textColor="var(--accent-text)"
            label={`接受率 ${latestPct !== null ? `${latestPct.toFixed(1)}%` : '—'}`}
          />
          <LegendSwatch
            color="var(--ok)"
            label={`平均 ${latestLen !== null ? `${latestLen.toFixed(2)} tok/步` : '—'}`}
          />
        </div>
      </div>
      <div className="chart-card-body">
        {!hasData || points.length < 2 ? (
          <div
            style={{
              minHeight: 176,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              textAlign: 'center',
              padding: '12px 16px',
              color: 'var(--text-muted)',
              fontSize: 'var(--text-xs)',
              border: '1px dashed var(--border-hairline)',
              borderRadius: 'var(--r-sm)',
            }}
          >
            已启用投机解码，等待至少 2 个验证采样点后绘制实时趋势…
          </div>
        ) : (
          <svg
            viewBox="0 0 720 196"
            style={{ width: '100%', height: 196, display: 'block', cursor: 'crosshair' }}
            onMouseMove={onMouseMove}
            onMouseLeave={onMouseLeave}
          >
            <defs>
              <linearGradient id="sm75-spec-fill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="var(--accent)" stopOpacity="0.18" />
                <stop offset="100%" stopColor="var(--accent)" stopOpacity="0.01" />
              </linearGradient>
            </defs>
            {yTicks.map((ratio) => {
              const y = baseY - ratio * plotH;
              return (
                <g key={ratio}>
                  <line
                    x1={padL}
                    y1={y}
                    x2={padL + plotW}
                    y2={y}
                    stroke="var(--border-hairline)"
                    strokeWidth="1"
                    strokeDasharray={ratio === 0 ? undefined : '4 4'}
                  />
                  <text
                    x={padL - 7}
                    y={y + 4}
                    textAnchor="end"
                    fill="var(--accent-text)"
                    fontSize="12"
                    fontFamily="var(--font-mono)"
                  >
                    {Math.round(ratio * 100)}%
                  </text>
                  <text
                    x={padL + plotW + 7}
                    y={y + 4}
                    textAnchor="start"
                    fill="var(--ok)"
                    fontSize="12"
                    fontFamily="var(--font-mono)"
                  >
                    {(ratio * rightMax).toFixed(1)}
                  </text>
                </g>
              );
            })}
            {xTickIndices.map((idx) => (
              <text
                key={idx}
                x={xOf(idx)}
                y={H - 7}
                textAnchor={idx === 0 ? 'start' : idx === points.length - 1 ? 'end' : 'middle'}
                fill="var(--text-muted)"
                fontSize="12"
                fontFamily="var(--font-mono)"
              >
                {fmtClock(points[idx].ts)}
              </text>
            ))}
            {pctArea && <path d={pctArea} fill="url(#sm75-spec-fill)" />}
            {pctLine && <path d={pctLine} fill="none" stroke="var(--accent)" strokeWidth="2" strokeLinejoin="round" />}
            {lenLine && <path d={lenLine} fill="none" stroke="var(--ok)" strokeWidth="2" strokeLinejoin="round" />}
            {hoverPt && (
              <g>
                <line
                  x1={hoverX}
                  y1={padT}
                  x2={hoverX}
                  y2={baseY}
                  stroke="var(--text-muted)"
                  strokeWidth="1"
                  strokeDasharray="3 3"
                />
                {hoverPt.specAcceptPct !== null && hoverPt.specAcceptPct !== undefined && !hoverPt.gap && (
                  <circle cx={hoverX} cy={yPct(hoverPt.specAcceptPct)} r="4" fill="var(--accent)" stroke="var(--bg-surface)" strokeWidth="1.5" />
                )}
                {hoverPt.specAcceptLen !== null && hoverPt.specAcceptLen !== undefined && !hoverPt.gap && (
                  <circle cx={hoverX} cy={yLen(hoverPt.specAcceptLen)} r="4" fill="var(--ok)" stroke="var(--bg-surface)" strokeWidth="1.5" />
                )}
              </g>
            )}
          </svg>
        )}

        {hoverPt && (
          <div
            style={{
              position: 'absolute',
              top: 8,
              ...(hoverX / W > 0.65 ? { left: 60 } : { right: 64 }),
              pointerEvents: 'none',
              background: 'var(--bg-elevated)',
              border: '1px solid var(--border-strong)',
              borderRadius: 'var(--r-sm)',
              boxShadow: 'var(--shadow-popover)',
              padding: '8px 11px',
              fontSize: 'var(--text-xs)',
              fontFamily: 'var(--font-mono)',
              display: 'flex',
              flexDirection: 'column',
              gap: 3,
              zIndex: 5,
            }}
          >
            <div style={{ color: 'var(--text-secondary)', marginBottom: 2 }}>{fmtClock(hoverPt.ts)}</div>
            <div style={{ color: 'var(--accent-text)' }}>
              接受率: {hoverPt.specAcceptPct !== null && hoverPt.specAcceptPct !== undefined && !hoverPt.gap ? `${hoverPt.specAcceptPct.toFixed(1)}%` : '—'}
            </div>
            <div style={{ color: 'var(--ok)' }}>
              平均接受长度: {hoverPt.specAcceptLen !== null && hoverPt.specAcceptLen !== undefined && !hoverPt.gap ? `${hoverPt.specAcceptLen.toFixed(2)} tok/步` : '—'}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

// ============================================================================
// Bare 36px 5-Minute Dual GPU Sparkline (Exact v0.2.0.0 fidelity)
// ============================================================================

export const GpuSparkline: React.FC<{ points: SparkPoint[]; idSuffix?: string | number }> = ({
  points,
}) => {
  const W = 400;
  const H = 36;
  const hasVram = points.some(
    (p) => p.vramPct !== null && p.vramPct !== undefined && Number.isFinite(p.vramPct),
  );
  const secondaryGetter = hasVram
    ? (p: SparkPoint) => p.vramPct ?? null
    : (p: SparkPoint) => p.tempC ?? null;
  const secondaryStroke = hasVram ? 'var(--gpu-spark-mem, #70bbff)' : 'var(--warn)';
  const tip = hasVram
    ? '绿：利用率 · 蓝：显存 · 最近 5 分钟'
    : '绿：利用率 · 橙：温度 · 最近 5 分钟';

  const buildPolylines = (getter: (p: SparkPoint) => number | null): string[] => {
    if (points.length < 2) return [];
    const segs: string[] = [];
    let cur: string[] = [];
    const hasRealTs = points.every((p) => Number.isFinite(p.ts) && p.ts > 1e8);
    const toMs = (ts: number) => (ts < 1e12 ? ts * 1000 : ts);
    const flush = () => {
      if (cur.length > 0) {
        segs.push(cur.join(' '));
        cur = [];
      }
    };
    points.forEach((p, idx) => {
      if (idx > 0 && hasRealTs && toMs(p.ts) - toMs(points[idx - 1].ts) > 15_000) {
        flush();
      }
      const v = getter(p);
      if (v === null || !Number.isFinite(v)) {
        flush();
        return;
      }
      const x = (idx / (points.length - 1)) * W;
      const y = 34 - Math.max(0, Math.min(100, v)) * 0.32;
      cur.push(`${x.toFixed(1)},${y.toFixed(1)}`);
    });
    flush();
    return segs;
  };

  const utilSegs = buildPolylines((p) => p.utilPct);
  const secSegs = buildPolylines(secondaryGetter);

  return (
    <div className="gpu-history" title={tip}>
      <svg
        width="100%"
        height={H}
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="none"
        role="img"
        aria-label="GPU 利用率和显存占用趋势，最近五分钟"
      >
        {utilSegs.map((pts, i) => (
          <polyline
            key={`u-${i}`}
            points={pts}
            fill="none"
            stroke="var(--gpu-spark-util, #62e0b6)"
            strokeWidth="1.8"
            strokeLinejoin="round"
            strokeLinecap="round"
            vectorEffect="non-scaling-stroke"
          />
        ))}
        {secSegs.map((pts, i) => (
          <polyline
            key={`m-${i}`}
            points={pts}
            fill="none"
            stroke={secondaryStroke}
            strokeWidth="1.8"
            strokeLinejoin="round"
            strokeLinecap="round"
            vectorEffect="non-scaling-stroke"
          />
        ))}
      </svg>
    </div>
  );
};

// ============================================================================
// Histogram Card (non-zero filtered bars, Y-axis ticks, %/count mode, table)
// ============================================================================

function bucketBarColor(idx: number, total: number): string {
  if (total <= 1) return 'var(--ok)';
  const r = idx / (total - 1);
  if (r <= 0.5) return 'var(--ok)';
  if (r <= 0.8) return 'var(--accent)';
  if (r <= 0.92) return 'var(--warn)';
  return 'var(--danger)';
}

function parseBucketLowerNum(b: UnifiedBucket, prevLe: string | null): number | null {
  if (b.lower !== undefined && b.lower !== null && Number.isFinite(b.lower)) return b.lower;
  if (prevLe && prevLe !== '+Inf' && prevLe !== 'Inf') {
    const n = parseFloat(prevLe);
    if (Number.isFinite(n)) return n;
  }
  return 0;
}

function latencyBucketColor(
  lowerNum: number | null,
  cumPctBefore: number,
  hist: UnifiedHistogram,
): string {
  if (lowerNum !== null && (hist.p50 !== null || hist.p90 !== null || hist.p99 !== null)) {
    if (hist.p99 !== null && Number.isFinite(hist.p99) && lowerNum >= hist.p99) return 'var(--danger)';
    if (hist.p90 !== null && Number.isFinite(hist.p90) && lowerNum >= hist.p90) return 'var(--warn)';
    if (hist.p50 !== null && Number.isFinite(hist.p50) && lowerNum > hist.p50) return 'var(--accent)';
    return 'var(--ok)';
  }
  if (cumPctBefore >= 99) return 'var(--danger)';
  if (cumPctBefore >= 90) return 'var(--warn)';
  if (cumPctBefore >= 50) return 'var(--accent)';
  return 'var(--ok)';
}

function useAutoSelectHistogram(items: UnifiedHistogram[]) {
  const userPickedEmptyRef = useRef(false);
  const [selectedKey, setSelectedKey] = useState<string>(() => {
    const firstPop = items.find((h) => h.count > 0);
    return firstPop?.key ?? items[0]?.key ?? '';
  });

  useEffect(() => {
    if (items.length === 0) return;
    const current = items.find((h) => h.key === selectedKey);
    const firstPop = items.find((h) => h.count > 0);
    if (!current) {
      userPickedEmptyRef.current = false;
      setSelectedKey(firstPop?.key ?? items[0].key);
      return;
    }
    if (current.count <= 0 && !userPickedEmptyRef.current && firstPop && firstPop.key !== current.key) {
      setSelectedKey(firstPop.key);
    }
  }, [items, selectedKey]);

  const select = (h: UnifiedHistogram) => {
    userPickedEmptyRef.current = h.count <= 0;
    setSelectedKey(h.key);
  };

  const selected = items.find((h) => h.key === selectedKey) ?? items[0] ?? null;
  return { selected, selectedKey: selected?.key ?? '', select };
}

const LATENCY_PILL_ORDER = ['ttft', 'itl', 'e2e'] as const;
const LATENCY_SHORT_LABEL: Record<string, string> = {
  ttft: 'TTFT',
  itl: 'ITL',
  e2e: 'E2E',
};
const LATENCY_FULL_LABEL: Record<string, string> = {
  ttft: 'TTFT 首字延迟',
  itl: 'ITL 字符间隔',
  e2e: 'E2E 端到端耗时',
};
const LENGTH_ALLOWED_KEYS = ['prompt_tokens', 'generation_tokens'] as const;
const LENGTH_SHORT_LABEL: Record<string, string> = {
  prompt_tokens: '输入 Prompt',
  generation_tokens: '输出 Generation',
};

const UnifiedHistogramBody: React.FC<{
  hist: UnifiedHistogram;
  unitMode: 'pct' | 'count';
  emptyText: string;
  hideStatsStrip?: boolean;
  barColorFn: (b: { lowerNum: number | null; cumPctBefore: number }, idx: number, total: number) => string;
}> = ({ hist, unitMode, emptyText, hideStatsStrip = false, barColorFn }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  useEffect(() => {
    setHoverIdx(null);
  }, [hist.key]);

  const allAnnotated = useMemo(() => {
    const raw = hist.buckets || [];
    const total = raw.reduce((acc, b) => acc + Math.max(0, b.count), 0) || hist.count || 0;
    let cumPct = 0;
    return raw.map((b, i) => {
      const prevLe = i > 0 ? raw[i - 1].le : null;
      const computedPct = total > 0 ? (b.count / total) * 100 : 0;
      const pct = b.pct > 0 ? b.pct : computedPct;
      const cumPctBefore = cumPct;
      cumPct += pct;
      return {
        ...b,
        pct,
        cumPctBefore,
        lowerNum: parseBucketLowerNum(b, prevLe),
        rangeLabel: formatBucketRange(b, prevLe, hist.unit),
      };
    });
  }, [hist.buckets, hist.count, hist.unit]);

  const populated = useMemo(() => allAnnotated.filter((b) => b.count > 0), [allAnnotated]);

  const metricOf = (b: { count: number; pct: number }) => (unitMode === 'pct' ? b.pct : b.count);
  const rawMax = populated.length > 0 ? Math.max(...populated.map(metricOf), 0.1) : 1;
  const yMax = unitMode === 'pct' ? Math.min(100, Math.max(10, Math.ceil(rawMax / 10) * 10)) : niceIntMax(rawMax, 4);

  const W = 580;
  const H = 185;
  const padL = 46;
  const padR = 12;
  const padT = 14;
  const padB = 28;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const baseY = padT + plotH;
  const yTicks = [0, 0.5, 1];
  const hovered = hoverIdx !== null ? populated[hoverIdx] : null;

  const labelIndices = useMemo(() => {
    const n = populated.length;
    if (n <= 6) return new Set(populated.map((_, i) => i));
    const step = Math.ceil((n - 1) / 5);
    const s = new Set<number>([0, n - 1]);
    for (let i = step; i < n - 1; i += step) s.add(i);
    return s;
  }, [populated]);

  return (
    <>
      {!hideStatsStrip && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center', fontSize: 'var(--text-xs)' }}>
          <span className="chip mono tnum">样本 {Math.round(hist.count).toLocaleString()}</span>
          <span className="chip chip-ok mono tnum">
            P50 {hist.p50Overflow ? '>' : ''}
            {fmtHistVal(hist.p50, hist.unit)}
          </span>
          <span className="chip chip-warn mono tnum">
            P90 {hist.p90Overflow ? '>' : ''}
            {fmtHistVal(hist.p90, hist.unit)}
          </span>
          <span className="chip chip-danger mono tnum">
            P99 {hist.p99Overflow ? '>' : ''}
            {fmtHistVal(hist.p99, hist.unit)}
          </span>
          <span className="chip mono tnum">均值 {fmtHistVal(hist.mean, hist.unit)}</span>
        </div>
      )}

      {hist.count <= 0 || populated.length === 0 ? (
        <div
          className="dist-empty-compact"
          style={{
            minHeight: 100,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            textAlign: 'center',
            padding: '12px 16px',
            color: 'var(--text-muted)',
            fontSize: 'var(--text-xs)',
            border: '1px dashed var(--border-hairline)',
            borderRadius: 'var(--r-sm)',
          }}
        >
          {emptyText}
        </div>
      ) : (
        <div style={{ position: 'relative' }}>
          <svg
            viewBox={`0 0 ${W} ${H}`}
            style={{ width: '100%', height: 185, display: 'block' }}
            onMouseLeave={() => setHoverIdx(null)}
          >
            {yTicks.map((ratio) => {
              const y = baseY - ratio * plotH;
              const val = yMax * ratio;
              return (
                <g key={ratio}>
                  <line
                    x1={padL}
                    y1={y}
                    x2={padL + plotW}
                    y2={y}
                    stroke="var(--border-hairline)"
                    strokeWidth="1"
                    strokeDasharray={ratio === 0 ? undefined : '3 3'}
                  />
                  <text
                    x={padL - 6}
                    y={y + 4}
                    textAnchor="end"
                    fill="var(--text-muted)"
                    fontSize="12"
                    fontFamily="var(--font-mono)"
                  >
                    {unitMode === 'pct' ? `${Math.round(val)}%` : fmtCompactNum(Math.round(val))}
                  </text>
                </g>
              );
            })}

            {populated.map((b, idx) => {
              const slotW = plotW / populated.length;
              const barW = Math.min(58, Math.max(10, slotW - 8));
              const x = padL + idx * slotW + (slotW - barW) / 2;
              const val = metricOf(b);
              const barH = Math.max(4, Math.min(1, val / yMax) * plotH);
              const y = baseY - barH;
              const isHover = hoverIdx === idx;
              const showLabel = labelIndices.has(idx);
              return (
                <g key={`${b.le}-${idx}`} onMouseEnter={() => setHoverIdx(idx)} style={{ cursor: 'pointer' }}>
                  <rect x={padL + idx * slotW} y={padT} width={slotW} height={plotH + padB} fill="transparent" />
                  <rect
                    x={x}
                    y={y}
                    width={barW}
                    height={barH}
                    rx="3"
                    fill={barColorFn(b, idx, populated.length)}
                    opacity={isHover ? 1 : 0.88}
                  />
                  {showLabel && (
                    <text
                      x={x + barW / 2}
                      y={H - 8}
                      textAnchor="middle"
                      fill="var(--text-muted)"
                      fontSize="12"
                      fontFamily="var(--font-mono)"
                    >
                      {b.rangeLabel}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
          {hovered && (
            <div
              style={{
                position: 'absolute',
                top: 4,
                right: 6,
                padding: '5px 9px',
                borderRadius: 'var(--r-sm)',
                background: 'var(--bg-elevated)',
                border: '1px solid var(--border-strong)',
                boxShadow: 'var(--shadow-popover)',
                fontSize: 'var(--text-xs)',
                fontFamily: 'var(--font-mono)',
                color: 'var(--text-primary)',
                pointerEvents: 'none',
              }}
            >
              {hovered.rangeLabel}: {Math.round(hovered.count).toLocaleString()} ({hovered.pct.toFixed(1)}%)
            </div>
          )}
        </div>
      )}

      {allAnnotated.length > 0 && (
        <details style={{ fontSize: 'var(--text-xs)' }}>
          <summary
            style={{
              cursor: 'pointer',
              color: 'var(--text-secondary)',
              userSelect: 'none',
              display: 'inline-flex',
              alignItems: 'center',
              gap: 4,
              listStyle: 'none',
            }}
          >
            <ChevronRight size={13} />
            <span>分桶明细（共 {allAnnotated.length} 桶 · 非零 {populated.length}）</span>
          </summary>
          <div className="data-table-wrap" style={{ marginTop: 6, maxHeight: 200, overflowY: 'auto' }}>
            <table className="data-table" style={{ fontSize: 'var(--text-xs)' }}>
              <thead>
                <tr>
                  <th style={{ padding: '6px 8px' }}>区间</th>
                  <th className="num" style={{ padding: '6px 8px' }}>计数</th>
                  <th className="num" style={{ padding: '6px 8px' }}>占比</th>
                </tr>
              </thead>
              <tbody>
                {allAnnotated.map((b, idx) => (
                  <tr key={`${b.le}-${idx}`} style={b.count === 0 ? { opacity: 0.45 } : undefined}>
                    <td className="mono" style={{ padding: '5px 8px' }}>{b.rangeLabel}</td>
                    <td className="num mono tnum" style={{ padding: '5px 8px' }}>{Math.round(b.count).toLocaleString()}</td>
                    <td className="num mono tnum" style={{ padding: '5px 8px' }}>{b.pct.toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
    </>
  );
};

// ============================================================================
// Consolidated Latency Trend & Distribution Card (TTFT / ITL / E2E + [趋势 | 分布])
// ============================================================================

const SingleLatencyTrendPlot: React.FC<{
  metricKey: 'ttft' | 'itl' | 'e2e';
  points: UnifiedSeriesPoint[];
  activeRunning?: number | null;
  onSwitchToDist: () => void;
}> = ({ metricKey, points, activeRunning = null, onSwitchToDist }) => {
  const W = 580;
  const H = 185;
  const padL = 52;
  const padR = 14;
  const padT = 14;
  const padB = 28;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const baseY = padT + plotH;

  const getMetricVal = (p: UnifiedSeriesPoint): number | null => {
    const raw =
      metricKey === 'ttft'
        ? p.ttftP50Ms
        : metricKey === 'itl'
          ? p.itlP50Ms
          : p.e2eP50Ms;
    return typeof raw === 'number' && Number.isFinite(raw) && raw >= 0 ? raw : null;
  };

  const strokeColor =
    metricKey === 'ttft' ? 'var(--accent)' : metricKey === 'itl' ? 'var(--ok)' : 'var(--warn)';
  const textColor =
    metricKey === 'ttft' ? 'var(--accent-text)' : metricKey === 'itl' ? 'var(--ok)' : 'var(--warn)';
  const gradId = `sm75-lat-single-${metricKey}`;

  const vals = useMemo(
    () =>
      points
        .filter((p) => !p.gap)
        .map(getMetricVal)
        .filter((v): v is number => v !== null),
    [points, metricKey],
  );
  const yMax = useMemo(
    () => niceMax((vals.length ? Math.max(...vals) : 50) * 1.15, metricKey === 'itl' ? 10 : 50),
    [vals, metricKey],
  );

  const xOf = (i: number) => (points.length <= 1 ? padL + plotW / 2 : padL + (i / (points.length - 1)) * plotW);
  const yOf = (v: number) => baseY - Math.min(1, Math.max(0, v / yMax)) * plotH;
  const { hoverIdx, onMouseMove, onMouseLeave } = useChartHover(points, padL, plotW, W);
  const hoverPt = hoverIdx !== null ? points[hoverIdx] : null;
  const hoverX = hoverIdx !== null ? xOf(hoverIdx) : 0;
  const hoverVal = hoverPt && !hoverPt.gap ? getMetricVal(hoverPt) : null;

  const yTicks = [0, 0.5, 1];
  const xTickIndices = useMemo(() => {
    if (points.length === 0) return [];
    if (points.length <= 4) return points.map((_, i) => i);
    return [0, Math.floor((points.length - 1) / 3), Math.floor(((points.length - 1) * 2) / 3), points.length - 1];
  }, [points]);

  const linePath = buildConnectedSparsePath(points, getMetricVal, xOf, yOf);
  const areaPath = buildSparseAreaPath(points, getMetricVal, xOf, yOf, baseY);

  if (vals.length === 0) {
    return (
      <div
        className="dist-empty-compact"
        style={{
          minHeight: 165,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          gap: 8,
          textAlign: 'center',
          padding: '12px 16px',
          color: 'var(--text-muted)',
          fontSize: 'var(--text-xs)',
          border: '1px dashed var(--border-hairline)',
          borderRadius: 'var(--r-sm)',
        }}
      >
        <span>
          {metricKey === 'e2e'
            ? 'E2E 实时趋势暂无序列点，可切换至分布查看直方图'
            : `等待 ${LATENCY_SHORT_LABEL[metricKey]} 实时延迟样本${activeRunning !== null && activeRunning > 0 ? `（进行中 ${Math.round(activeRunning)} 个请求）` : ''}`}
        </span>
        {metricKey === 'e2e' && (
          <button type="button" className="btn btn-xs" onClick={onSwitchToDist}>
            查看分布
          </button>
        )}
      </div>
    );
  }

  return (
    <div style={{ position: 'relative' }}>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        style={{ width: '100%', height: 185, display: 'block', cursor: 'crosshair' }}
        onMouseMove={onMouseMove}
        onMouseLeave={onMouseLeave}
      >
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={strokeColor} stopOpacity="0.22" />
            <stop offset="100%" stopColor={strokeColor} stopOpacity="0.01" />
          </linearGradient>
        </defs>
        {yTicks.map((ratio) => {
          const y = baseY - ratio * plotH;
          return (
            <g key={ratio}>
              <line
                x1={padL}
                y1={y}
                x2={padL + plotW}
                y2={y}
                stroke="var(--border-hairline)"
                strokeWidth="1"
                strokeDasharray={ratio === 0 ? undefined : '3 3'}
              />
              <text
                x={padL - 6}
                y={y + 4}
                textAnchor="end"
                fill={textColor}
                fontSize="12"
                fontFamily="var(--font-mono)"
              >
                {fmtMsTick(yMax * ratio)}
              </text>
            </g>
          );
        })}
        {xTickIndices.map((idx) => (
          <text
            key={idx}
            x={xOf(idx)}
            y={H - 7}
            textAnchor={idx === 0 ? 'start' : idx === points.length - 1 ? 'end' : 'middle'}
            fill="var(--text-muted)"
            fontSize="12"
            fontFamily="var(--font-mono)"
          >
            {fmtClock(points[idx].ts)}
          </text>
        ))}
        {areaPath && <path d={areaPath} fill={`url(#${gradId})`} />}
        {linePath && <path d={linePath} fill="none" stroke={strokeColor} strokeWidth="2" strokeLinejoin="round" />}
        {points.map((p, idx) => {
          const v = p.gap ? null : getMetricVal(p);
          if (v === null) return null;
          return (
            <circle
              key={idx}
              cx={xOf(idx)}
              cy={yOf(v)}
              r={vals.length <= 2 ? 3.6 : 2.6}
              fill={strokeColor}
              stroke="var(--bg-surface)"
              strokeWidth="1.2"
            />
          );
        })}
        {hoverPt && (
          <g>
            <line
              x1={hoverX}
              y1={padT}
              x2={hoverX}
              y2={baseY}
              stroke="var(--text-muted)"
              strokeWidth="1"
              strokeDasharray="3 3"
            />
            {hoverVal !== null && (
              <circle
                cx={hoverX}
                cy={yOf(hoverVal)}
                r="4.5"
                fill={strokeColor}
                stroke="var(--bg-surface)"
                strokeWidth="1.5"
              />
            )}
          </g>
        )}
      </svg>
      {hoverPt && (
        <div
          style={{
            position: 'absolute',
            top: 4,
            ...(hoverX / W > 0.62 ? { left: 58 } : { right: 10 }),
            pointerEvents: 'none',
            background: 'var(--bg-elevated)',
            border: '1px solid var(--border-strong)',
            borderRadius: 'var(--r-sm)',
            boxShadow: 'var(--shadow-popover)',
            padding: '5px 9px',
            fontSize: 'var(--text-xs)',
            fontFamily: 'var(--font-mono)',
            zIndex: 5,
          }}
        >
          <div style={{ color: 'var(--text-secondary)' }}>{fmtClock(hoverPt.ts)}</div>
          <div style={{ color: textColor }}>
            {LATENCY_SHORT_LABEL[metricKey]} P50: {hoverVal !== null ? fmtHistVal(hoverVal, 'ms') : '—'}
          </div>
        </div>
      )}
    </div>
  );
};

export const UnifiedLatencyDistChart: React.FC<{
  histograms: UnifiedHistogram[];
  points?: UnifiedSeriesPoint[];
  unitMode?: 'pct' | 'count';
  activeRunning?: number | null;
}> = ({ histograms, points = [], unitMode = 'pct', activeRunning = null }) => {
  const [viewMode, setViewMode] = useState<'trend' | 'dist'>('trend');

  // Consolidated latency trend/distribution card: exposes ONLY TTFT, ITL, E2E.
  const ordered = useMemo(() => {
    return LATENCY_PILL_ORDER.map((key) => {
      const existing = histograms.find((h) => h.key === key);
      if (existing) return existing;
      return {
        key,
        label: LATENCY_FULL_LABEL[key] || key.toUpperCase(),
        unit: 's',
        count: 0,
        sum: null,
        mean: null,
        p50: null,
        p90: null,
        p99: null,
        buckets: [],
      } as UnifiedHistogram;
    });
  }, [histograms]);

  const { selected, selectedKey, select } = useAutoSelectHistogram(ordered);
  const activeKey = (selectedKey === 'itl' || selectedKey === 'e2e' ? selectedKey : 'ttft') as
    | 'ttft'
    | 'itl'
    | 'e2e';
  const emptyText =
    activeRunning !== null && activeRunning > 0
      ? `当前窗口暂无已触发此项统计的样本（进行中 ${Math.round(activeRunning)} 个请求）`
      : '当前时间窗口暂无延迟分布样本';

  return (
    <div className="chart-card" data-testid="unified-latency-dist">
      <div className="chart-card-head">
        <span className="chart-card-title">延迟趋势与分布</span>
        <div className="seg-tabs" role="tablist" aria-label="延迟视图模式">
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === 'trend'}
            className={`seg-tab${viewMode === 'trend' ? ' active' : ''}`}
            data-testid="latency-mode-trend"
            onClick={() => setViewMode('trend')}
          >
            趋势
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === 'dist'}
            className={`seg-tab${viewMode === 'dist' ? ' active' : ''}`}
            data-testid="latency-mode-dist"
            onClick={() => setViewMode('dist')}
          >
            分布
          </button>
        </div>
      </div>

      <div
        className="metric-pill-bar"
        role="tablist"
        aria-label="延迟指标切换"
        style={{ display: 'flex', alignItems: 'center', gap: 6, overflowX: 'auto', paddingBottom: 2 }}
      >
        {ordered.map((h) => {
          const active = h.key === activeKey;
          const isEmpty = h.count <= 0;
          const shortName = LATENCY_SHORT_LABEL[h.key] || h.key.toUpperCase();
          const valLabel =
            !isEmpty && h.p50 !== null
              ? `${h.p50Overflow ? '>' : ''}${fmtHistVal(h.p50, h.unit).replace(' ', '')}`
              : '';
          return (
            <button
              key={h.key}
              type="button"
              role="tab"
              aria-selected={active}
              data-testid={`latency-pill-${h.key}`}
              className={`metric-pill${active ? ' active' : ''}${isEmpty ? ' empty' : ''}`}
              onClick={() => select(h)}
              title={`${h.label} · 样本 ${Math.round(h.count).toLocaleString()}`}
            >
              <span>{shortName}</span>
              {valLabel && <span className="mono tnum">{valLabel}</span>}
            </button>
          );
        })}
      </div>

      {/* Single compact P50 / P90 / P99 + sample count stats strip */}
      {selected && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center', fontSize: 'var(--text-xs)' }}>
          <span className="chip mono tnum">样本 {Math.round(selected.count).toLocaleString()}</span>
          <span className="chip chip-ok mono tnum">
            P50 {selected.p50Overflow ? '>' : ''}
            {fmtHistVal(selected.p50, selected.unit)}
          </span>
          <span className="chip chip-warn mono tnum">
            P90 {selected.p90Overflow ? '>' : ''}
            {fmtHistVal(selected.p90, selected.unit)}
          </span>
          <span className="chip chip-danger mono tnum">
            P99 {selected.p99Overflow ? '>' : ''}
            {fmtHistVal(selected.p99, selected.unit)}
          </span>
        </div>
      )}

      {viewMode === 'trend' ? (
        <SingleLatencyTrendPlot
          metricKey={activeKey}
          points={points}
          activeRunning={activeRunning}
          onSwitchToDist={() => setViewMode('dist')}
        />
      ) : !selected ? (
        <div
          className="dist-empty-compact"
          style={{
            minHeight: 100,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            color: 'var(--text-muted)',
            fontSize: 'var(--text-xs)',
            border: '1px dashed var(--border-hairline)',
            borderRadius: 'var(--r-sm)',
          }}
        >
          {emptyText}
        </div>
      ) : (
        <UnifiedHistogramBody
          hist={selected}
          unitMode={unitMode}
          emptyText={emptyText}
          hideStatsStrip
          barColorFn={(b) => latencyBucketColor(b.lowerNum, b.cumPctBefore, selected)}
        />
      )}
    </div>
  );
};

// ============================================================================
// Consolidated Token Length Distribution Card (输入 Prompt / 输出 Generation + [比例 % | 样本数])
// ============================================================================

export const UnifiedLengthDistChart: React.FC<{
  histograms: UnifiedHistogram[];
  unitMode?: 'pct' | 'count';
  onUnitModeChange?: (mode: 'pct' | 'count') => void;
}> = ({ histograms, unitMode: externalUnit, onUnitModeChange }) => {
  const [internalUnit, setInternalUnit] = useState<'pct' | 'count'>('pct');
  const unitMode = externalUnit ?? internalUnit;
  const setUnitMode = (next: 'pct' | 'count') => {
    setInternalUnit(next);
    onUnitModeChange?.(next);
  };

  // Consolidated token length distribution card: exposes ONLY 输入 Prompt and 输出 Generation.
  const ordered = useMemo(() => {
    return LENGTH_ALLOWED_KEYS.map((key) => {
      const existing = histograms.find((h) => h.key === key);
      if (existing) return existing;
      return {
        key,
        label: LENGTH_SHORT_LABEL[key] || key,
        unit: 'tok',
        count: 0,
        sum: null,
        mean: null,
        p50: null,
        p90: null,
        p99: null,
        buckets: [],
      } as UnifiedHistogram;
    });
  }, [histograms]);

  const { selected, selectedKey, select } = useAutoSelectHistogram(ordered);
  const popCount = ordered.filter((h) => h.count > 0).length;
  const allEmpty = popCount === 0;
  const emptyText = allEmpty ? '当前时间窗口暂无 Token 长度样本' : '当前窗口暂无此项长度样本，可切换上方指标';
  const primaryColor = selected?.key === 'generation_tokens' ? 'var(--ok)' : 'var(--accent)';

  return (
    <div className="chart-card" data-testid="unified-length-dist">
      <div className="chart-card-head">
        <span className="chart-card-title">Token 长度分布</span>
        <div className="seg-tabs" role="tablist" aria-label="Token 分布纵轴单位">
          <button
            type="button"
            role="tab"
            aria-selected={unitMode === 'pct'}
            className={`seg-tab${unitMode === 'pct' ? ' active' : ''}`}
            data-testid="length-unit-pct"
            onClick={() => setUnitMode('pct')}
          >
            比例 %
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={unitMode === 'count'}
            className={`seg-tab${unitMode === 'count' ? ' active' : ''}`}
            data-testid="length-unit-count"
            onClick={() => setUnitMode('count')}
          >
            样本数
          </button>
        </div>
      </div>

      <div
        className="metric-pill-bar"
        role="tablist"
        aria-label="Token 长度指标切换"
        style={{ display: 'flex', alignItems: 'center', gap: 6, overflowX: 'auto', paddingBottom: 2 }}
      >
        {ordered.map((h) => {
          const active = h.key === selectedKey;
          const isEmpty = h.count <= 0;
          const shortName = LENGTH_SHORT_LABEL[h.key] || h.label;
          const valLabel =
            !isEmpty && h.p50 !== null
              ? `${h.p50Overflow ? '>' : ''}${fmtHistVal(h.p50, h.unit)}`
              : '';
          return (
            <button
              key={h.key}
              type="button"
              role="tab"
              aria-selected={active}
              data-testid={`length-pill-${h.key}`}
              className={`metric-pill${active ? ' active' : ''}${isEmpty ? ' empty' : ''}`}
              onClick={() => select(h)}
              title={`${h.label} · 样本 ${Math.round(h.count).toLocaleString()}`}
            >
              <span>{shortName}</span>
              {valLabel && <span className="mono tnum">{valLabel}</span>}
            </button>
          );
        })}
      </div>

      {!selected ? (
        <div
          className="dist-empty-compact"
          style={{
            minHeight: 100,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            color: 'var(--text-muted)',
            fontSize: 'var(--text-xs)',
            border: '1px dashed var(--border-hairline)',
            borderRadius: 'var(--r-sm)',
          }}
        >
          {emptyText}
        </div>
      ) : (
        <UnifiedHistogramBody
          hist={selected}
          unitMode={unitMode}
          emptyText={emptyText}
          barColorFn={() => primaryColor}
        />
      )}
    </div>
  );
};

function fmtBound(val: string | number | null | undefined, unit: string): string {
  if (val === null || val === undefined) return '—';
  const s = String(val);
  if (s === '+Inf' || s === 'Inf') return '+Inf';
  const num = typeof val === 'number' ? val : parseFloat(s);
  if (!Number.isFinite(num)) return s;
  if (unit === 's') return num === 0 ? '0' : num < 1 ? `${Math.round(num * 1000)}ms` : `${num % 1 === 0 ? num : num.toFixed(1)}s`;
  return fmtCompactNum(num);
}

function formatBucketRange(b: UnifiedBucket, prevLe: string | null, unit: string): string {
  const isInf = b.le === '+Inf' || b.le === 'Inf' || b.upper === null && b.lower !== undefined && b.le.includes('Inf');
  if (b.lower !== undefined && b.lower !== null) {
    if (isInf || b.upper === null || b.upper === undefined) {
      return `> ${fmtBound(b.lower, unit)}`;
    }
    return `${fmtBound(b.lower, unit)}–${fmtBound(b.upper, unit)}`;
  }
  if (isInf) {
    return prevLe ? `> ${fmtBound(prevLe, unit)}` : '+Inf';
  }
  if (prevLe && prevLe !== '+Inf' && prevLe !== 'Inf') {
    return `${fmtBound(prevLe, unit)}–${fmtBound(b.le, unit)}`;
  }
  return `0–${fmtBound(b.le, unit)}`;
}

export const HistogramCard: React.FC<{
  hist: UnifiedHistogram;
  unitMode?: 'pct' | 'count';
  focused?: boolean;
}> = ({ hist, unitMode = 'pct', focused = false }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const allAnnotated = useMemo(() => {
    const raw = hist.buckets || [];
    const total = raw.reduce((acc, b) => acc + Math.max(0, b.count), 0) || hist.count || 0;
    return raw.map((b, i) => {
      const prevLe = i > 0 ? raw[i - 1].le : null;
      const computedPct = total > 0 ? (b.count / total) * 100 : 0;
      const pct = b.pct > 0 ? b.pct : computedPct;
      return {
        ...b,
        pct,
        rangeLabel: formatBucketRange(b, prevLe, hist.unit),
      };
    });
  }, [hist.buckets, hist.count, hist.unit]);

  // Filter out zero-count buckets so real populated bars fill the chart cleanly
  const populated = useMemo(() => allAnnotated.filter((b) => b.count > 0), [allAnnotated]);

  const metricOf = (b: { count: number; pct: number }) => (unitMode === 'pct' ? b.pct : b.count);
  const rawMax = populated.length > 0 ? Math.max(...populated.map(metricOf), 0.1) : 1;
  const yMax = unitMode === 'pct' ? Math.min(100, Math.max(10, Math.ceil(rawMax / 10) * 10)) : niceIntMax(rawMax, 4);

  const W = focused ? 720 : 340;
  const H = focused ? 220 : 128;
  const padL = 42;
  const padR = 10;
  const padT = 12;
  const padB = 26;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const baseY = padT + plotH;

  const hovered = hoverIdx !== null ? populated[hoverIdx] : null;
  const yTicks = [0, 0.5, 1];

  return (
    <div className="chart-card" data-testid={`hist-${hist.key}`}>
      <div className="chart-card-head">
        <span className="chart-card-title">{hist.label}</span>
        <span className="chip mono tnum">样本 {Math.round(hist.count)}</span>
      </div>

      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, fontSize: 'var(--text-xs)' }}>
        <span className="chip chip-ok mono tnum">
          P50 {hist.p50Overflow ? '>' : ''}
          {fmtHistVal(hist.p50, hist.unit)}
        </span>
        <span className="chip chip-warn mono tnum">
          P90 {hist.p90Overflow ? '>' : ''}
          {fmtHistVal(hist.p90, hist.unit)}
        </span>
        <span className="chip chip-danger mono tnum">
          P99 {hist.p99Overflow ? '>' : ''}
          {fmtHistVal(hist.p99, hist.unit)}
        </span>
        <span className="chip mono tnum">均值 {fmtHistVal(hist.mean, hist.unit)}</span>
      </div>

      {hist.count <= 0 || populated.length === 0 ? (
        <div
          style={{
            height: focused ? 180 : 96,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            color: 'var(--text-muted)',
            fontSize: 'var(--text-xs)',
            border: '1px dashed var(--border-hairline)',
            borderRadius: 'var(--r-sm)',
          }}
        >
          当前时间窗口暂无样本
        </div>
      ) : (
        <div style={{ position: 'relative' }}>
          <svg
            viewBox={`0 0 ${W} ${H}`}
            style={{ width: '100%', height: focused ? 220 : 128, display: 'block' }}
            onMouseLeave={() => setHoverIdx(null)}
          >
            {yTicks.map((ratio) => {
              const y = baseY - ratio * plotH;
              const val = yMax * ratio;
              return (
                <g key={ratio}>
                  <line
                    x1={padL}
                    y1={y}
                    x2={padL + plotW}
                    y2={y}
                    stroke="var(--border-hairline)"
                    strokeWidth="1"
                    strokeDasharray={ratio === 0 ? undefined : '3 3'}
                  />
                  <text
                    x={padL - 6}
                    y={y + 4}
                    textAnchor="end"
                    fill="var(--text-muted)"
                    fontSize="12"
                    fontFamily="var(--font-mono)"
                  >
                    {unitMode === 'pct' ? `${Math.round(val)}%` : fmtCompactNum(Math.round(val))}
                  </text>
                </g>
              );
            })}

            {populated.map((b, idx) => {
              const slotW = plotW / populated.length;
              const barW = Math.min(focused ? 64 : 44, Math.max(8, slotW - 6));
              const x = padL + idx * slotW + (slotW - barW) / 2;
              const val = metricOf(b);
              const barH = Math.max(4, Math.min(1, val / yMax) * plotH);
              const y = baseY - barH;
              const isHover = hoverIdx === idx;
              const showLabel =
                populated.length <= (focused ? 10 : 5) ||
                idx === 0 ||
                idx === populated.length - 1 ||
                idx === Math.floor(populated.length / 2);
              return (
                <g key={`${b.le}-${idx}`} onMouseEnter={() => setHoverIdx(idx)} style={{ cursor: 'pointer' }}>
                  <rect x={padL + idx * slotW} y={padT} width={slotW} height={plotH + padB} fill="transparent" />
                  <rect
                    x={x}
                    y={y}
                    width={barW}
                    height={barH}
                    rx="3"
                    fill={bucketBarColor(idx, populated.length)}
                    opacity={isHover ? 1 : 0.85}
                  />
                  {showLabel && (
                    <text
                      x={x + barW / 2}
                      y={H - 8}
                      textAnchor="middle"
                      fill="var(--text-muted)"
                      fontSize="12"
                      fontFamily="var(--font-mono)"
                    >
                      {b.rangeLabel}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
          {hovered && (
            <div
              style={{
                position: 'absolute',
                top: 2,
                right: 4,
                padding: '4px 9px',
                borderRadius: 'var(--r-sm)',
                background: 'var(--bg-elevated)',
                border: '1px solid var(--border-strong)',
                boxShadow: 'var(--shadow-popover)',
                fontSize: 'var(--text-xs)',
                fontFamily: 'var(--font-mono)',
                color: 'var(--text-primary)',
                pointerEvents: 'none',
              }}
            >
              {hovered.rangeLabel}: {Math.round(hovered.count)} ({hovered.pct.toFixed(1)}%)
            </div>
          )}
        </div>
      )}

      {allAnnotated.length > 0 && (
        <details style={{ fontSize: 'var(--text-xs)' }}>
          <summary
            style={{
              cursor: 'pointer',
              color: 'var(--text-secondary)',
              userSelect: 'none',
              display: 'inline-flex',
              alignItems: 'center',
              gap: 4,
              listStyle: 'none',
            }}
          >
            <ChevronRight size={13} />
            <span>分桶明细（共 {allAnnotated.length} 桶 · 非零 {populated.length}）</span>
          </summary>
          <div className="data-table-wrap" style={{ marginTop: 6, maxHeight: 200, overflowY: 'auto' }}>
            <table className="data-table" style={{ fontSize: 'var(--text-xs)' }}>
              <thead>
                <tr>
                  <th style={{ padding: '6px 8px' }}>区间</th>
                  <th className="num" style={{ padding: '6px 8px' }}>
                    计数
                  </th>
                  <th className="num" style={{ padding: '6px 8px' }}>
                    占比
                  </th>
                </tr>
              </thead>
              <tbody>
                {allAnnotated.map((b, idx) => (
                  <tr
                    key={`${b.le}-${idx}`}
                    style={b.count === 0 ? { opacity: 0.45 } : undefined}
                  >
                    <td className="mono" style={{ padding: '5px 8px' }}>
                      {b.rangeLabel}
                    </td>
                    <td className="num mono tnum" style={{ padding: '5px 8px' }}>
                      {Math.round(b.count)}
                    </td>
                    <td className="num mono tnum" style={{ padding: '5px 8px' }}>
                      {b.pct.toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
    </div>
  );
};

// ============================================================================
// Speculative Decoding Per-Position Acceptance Bars & Dedicated Effect Card
// ============================================================================

export const SpecPerPosBars: React.FC<{ positions: SpecPosBar[] }> = ({ positions }) => {
  if (positions.length === 0) {
    return (
      <div
        className="muted"
        style={{
          padding: '10px 12px',
          borderRadius: 'var(--r-sm)',
          border: '1px dashed var(--border-hairline)',
          fontSize: 'var(--text-xs)',
          textAlign: 'center',
        }}
      >
        尚无逐位草稿验证样本
      </div>
    );
  }
  const hasZero = positions.some((p) => p.position === 0);
  return (
    <div className="spec-pos-list">
      {positions.map((pos, idx) => {
        const displayIdx = hasZero ? pos.position + 1 : pos.position > 0 ? pos.position : idx + 1;
        const pct =
          pos.ratePct !== null && Number.isFinite(pos.ratePct)
            ? Math.min(100, Math.max(0, pos.ratePct))
            : 0;
        const barColor =
          pos.ratePct === null
            ? 'var(--text-muted)'
            : pct >= 75
              ? 'var(--ok)'
              : pct >= 50
                ? 'var(--accent)'
                : pct >= 25
                  ? 'var(--warn)'
                  : 'var(--danger)';
        const textColor =
          pos.ratePct === null
            ? 'var(--text-muted)'
            : pct >= 75
              ? 'var(--ok)'
              : pct >= 50
                ? 'var(--accent-text)'
                : pct >= 25
                  ? 'var(--warn)'
                  : 'var(--danger)';
        return (
          <div
            key={`${displayIdx}-${idx}`}
            className="spec-pos-row"
            title={`第 ${displayIdx} 位草稿 Token：接受率 ${pos.ratePct !== null ? `${pct.toFixed(1)}%` : '—'}（接受 ${Math.round(pos.count).toLocaleString()} 次）`}
          >
            <span className="spec-pos-label">第 {displayIdx} 位草稿</span>
            <div className="spec-pos-track">
              <div
                className="spec-pos-fill"
                style={{
                  width: `${pct}%`,
                  background: barColor,
                }}
              />
            </div>
            <span className="spec-pos-rate mono tnum" style={{ color: textColor }}>
              {pos.ratePct !== null ? `${pct.toFixed(1)}%` : '—'}
            </span>
            <span className="spec-pos-count mono tnum">
              {fmtCompactNum(Math.round(pos.count))} 次
            </span>
          </div>
        );
      })}
    </div>
  );
};

export interface SpecDecodeEffectCardProps {
  acceptPct: number | null;
  meanLen: number | null;
  acceptedTokens: number | null;
  proposedTokens: number | null;
  verifyRounds: number | null;
  positions: SpecPosBar[];
}

export const SpecDecodeEffectCard: React.FC<SpecDecodeEffectCardProps> = ({
  acceptPct,
  meanLen,
  acceptedTokens,
  proposedTokens,
  verifyRounds,
  positions,
}) => {
  const meanLabel =
    meanLen !== null && Number.isFinite(meanLen) ? `${meanLen.toFixed(2)} tok/步` : '— tok/步';
  const acceptToneColor =
    acceptPct === null || !Number.isFinite(acceptPct)
      ? 'var(--text-primary)'
      : acceptPct >= 70
        ? 'var(--ok)'
        : acceptPct >= 45
          ? 'var(--accent-text)'
          : 'var(--warn)';

  return (
    <div className="chart-card spec-effect-card" data-testid="spec-effect-card">
      <div className="chart-card-head">
        <span className="chart-card-title">投机解码效果</span>
        <span className="chip chip-accent mono tnum" style={{ height: 22, padding: '0 8px' }}>
          平均 {meanLabel}
        </span>
      </div>

      <div className="spec-kpi-grid">
        <div className="spec-kpi-tile">
          <span className="spec-kpi-label">总接受率</span>
          <strong className="spec-kpi-val" style={{ color: acceptToneColor }}>
            {acceptPct !== null && Number.isFinite(acceptPct) ? `${acceptPct.toFixed(1)}%` : '—'}
          </strong>
        </div>
        <div
          className="spec-kpi-tile"
          title={
            acceptedTokens !== null || proposedTokens !== null
              ? `接受 ${Math.round(acceptedTokens ?? 0).toLocaleString()} / 提议 ${Math.round(proposedTokens ?? 0).toLocaleString()} Token`
              : undefined
          }
        >
          <span className="spec-kpi-label">接受 / 提议 Token</span>
          <strong className="spec-kpi-val">
            {fmtCompactNum(acceptedTokens)} / {fmtCompactNum(proposedTokens)}
          </strong>
        </div>
        <div className="spec-kpi-tile">
          <span className="spec-kpi-label">验证轮次</span>
          <strong className="spec-kpi-val">
            {verifyRounds !== null && Number.isFinite(verifyRounds)
              ? Math.round(verifyRounds).toLocaleString()
              : '—'}
          </strong>
        </div>
      </div>

      <SpecPerPosBars positions={positions} />
    </div>
  );
};

// Re-export ChevronDown for convenience if callers want it
export { ChevronDown };
