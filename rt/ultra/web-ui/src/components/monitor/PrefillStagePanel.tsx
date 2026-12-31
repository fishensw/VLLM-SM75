import React, { useMemo, useState } from 'react';
import { Activity, CheckCircle2, ChevronRight, Copy, Zap } from 'lucide-react';
import '../../styles/prefill-b9.css';
import type {
  PrefillFastPathStatus,
  PrefillStageItem,
  PrefillStageTelemetry,
} from '../../api/types';

export interface PrefillStagePanelProps {
  prefillStages?: PrefillStageTelemetry | null;
  onCopy?: (text: string, label: string) => void;
}

export interface PrefillStageMicroBarProps {
  prefillStages?: PrefillStageTelemetry | null;
  onOpenDetail?: () => void;
}

type PrefillViewMode = 'last' | 'window';

interface StageMeta {
  order: number;
  zhLabel: string;
  shortLabel: string;
  desc: string;
  colorVar: string;
}

const STAGE_META_MAP: Record<string, StageMeta> = {
  embed_ple: {
    order: 0,
    zhLabel: '词嵌入与 PLE',
    shortLabel: '词嵌入/PLE',
    desc: '输入词嵌入查询与逐层嵌入投影计算',
    colorVar: 'var(--pf-embed-ple)',
  },
  hc: {
    order: 1,
    zhLabel: '超连接 HC',
    shortLabel: '超连接 HC',
    desc: '多流残差超连接混合与动态系数路由',
    colorVar: 'var(--pf-hc)',
  },
  gdn: {
    order: 2,
    zhLabel: '门控线性注意力 (GDN)',
    shortLabel: '线性注意力 GDN',
    desc: '门控增量网络分块递归与状态更新',
    colorVar: 'var(--pf-gdn)',
  },
  qsa_indexer: {
    order: 3,
    zhLabel: '稀疏注意力索引',
    shortLabel: '稀疏索引',
    desc: '块级稀疏注意力 Top-K 索引打分与筛选',
    colorVar: 'var(--pf-qsa-indexer)',
  },
  qsa_attn: {
    order: 4,
    zhLabel: '稀疏注意力计算',
    shortLabel: '稀疏注意力',
    desc: '稀疏块注意力核心矩阵乘与归一化',
    colorVar: 'var(--pf-qsa-attn)',
  },
  full_or_swa_attn: {
    order: 5,
    zhLabel: '全量 / 滑窗注意力',
    shortLabel: '全量/滑窗注意力',
    desc: '全局自注意力或局部滑动窗口注意力计算',
    colorVar: 'var(--pf-full-swa-attn)',
  },
  moe_or_mlp: {
    order: 6,
    zhLabel: 'MoE 专家 / 前馈网络',
    shortLabel: 'MoE/前馈',
    desc: '混合专家路由分发计算或稠密前馈网络',
    colorVar: 'var(--pf-moe-mlp)',
  },
  comm_ar: {
    order: 7,
    zhLabel: '多卡集合通信',
    shortLabel: '集合通信',
    desc: '跨卡张量与序列并行归约聚合同步',
    colorVar: 'var(--pf-comm-ar)',
  },
  lm_head: {
    order: 8,
    zhLabel: '输出投影头 (LM Head)',
    shortLabel: 'LM Head',
    desc: '末层归一化与词表 Logits 线性投影',
    colorVar: 'var(--pf-lm-head)',
  },
};

const FAST_PATH_DEFS: Array<{
  key: keyof PrefillFastPathStatus;
  label: string;
  tip: string;
}> = [
  {
    key: 'hcFp16Fused',
    label: 'FP16 融合超连接',
    tip: '残差超连接采用 FP16 融合算子，减少显存读写往返且保持数值无损',
  },
  {
    key: 'qsaRev32k',
    label: '逆序 32K 稀疏索引',
    tip: '长上下文采用逆序 32K 稀疏块索引扫描，降低索引阶段延迟',
  },
  {
    key: 'splitIndexQk',
    label: '零通信分片索引投影',
    tip: '稀疏索引投影按头分片本地计算，消除跨卡同步开销',
  },
  {
    key: 'moeGdnStrided',
    label: 'MoE/GDN 融合步幅',
    tip: 'MoE 专家与门控线性注意力采用融合步幅访存路径，提升带宽效率',
  },
  {
    key: 'asyncAgI32',
    label: '异步隐藏索引通信',
    tip: '32 位整型稀疏索引跨卡聚合与主计算流异步重叠隐藏',
  },
  {
    key: 'fp8HalfRing',
    label: 'FP8 半精度环形缓存',
    tip: '使用原生 FP8 稠密权重时激活 4 槽 LRU FP8→FP16 半精度环形缓存以加速预填充；关闭或非 FP8 权重时零显存开销',
  },
  {
    key: 'sp4L0Ple',
    label: 'Layer-0/1 分布式 PLE',
    tip: '首两层逐层嵌入采用四卡序列并行分布式计算，均衡首层预填负载',
  },
];

const INT8_TURBO_PATH_DEFS: Array<{
  key: keyof PrefillFastPathStatus;
  label: string;
  tip: string;
}> = [
  {
    key: 'hcInt8Imma',
    label: 'HC IMMA',
    tip: '极速 INT8：超连接预填启用 256T 双缓冲 130-TOPS INT8 IMMA 融合算子',
  },
  {
    key: 'prefillArI8',
    label: 'INT8 AR',
    tip: '极速 INT8：预填跨卡集合通信启用 INT8-g128 压缩传输（流量减半 48.4%，FP32 平衡树归约）',
  },
  {
    key: 'qsaIndexerI8',
    label: 'INT8 Indexer',
    tip: '极速 INT8：稀疏索引缓存启用 132B 页内 SoA + 130-TOPS IMMA 扫描',
  },
  {
    key: 'moeFp16Prescaled',
    label: 'MoE FP16-Pre',
    tip: '极速 INT8：Qwen4-FP8 MoE 预填启用精确 1/512 预缩放 2× HMMA 累加',
  },
];

const HAS_CJK_RE = /[\u4e00-\u9fff]/;

function safeNum(v: unknown): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : 0;
}

function getStageMeta(stageKey: string): StageMeta {
  return (
    STAGE_META_MAP[stageKey] || {
      order: 99,
      zhLabel: stageKey,
      shortLabel: stageKey,
      desc: '预填充子阶段耗时统计',
      colorVar: 'var(--pf-other)',
    }
  );
}

function resolveStageLabel(item: PrefillStageItem): string {
  const raw = typeof item.label === 'string' ? item.label.trim() : '';
  if (raw && HAS_CJK_RE.test(raw)) return raw;
  const meta = STAGE_META_MAP[item.stage];
  if (meta) return meta.zhLabel;
  return raw || item.stage;
}

function fmtStepMs(ms: number): string {
  const v = safeNum(ms);
  if (v <= 0) return '0.0 ms';
  if (v < 0.1) return `${v.toFixed(3)} ms`;
  if (v < 10) return `${v.toFixed(2)} ms`;
  return `${v.toFixed(1)} ms`;
}

function fmtWindowSecs(secs: number): string {
  const v = safeNum(secs);
  if (v <= 0) return '0.0 ms';
  if (v < 1) {
    const ms = v * 1000;
    return ms < 10 ? `${ms.toFixed(2)} ms` : `${ms.toFixed(1)} ms`;
  }
  return v >= 100 ? `${v.toFixed(1)} s` : `${v.toFixed(2)} s`;
}

function fmtPct(pct: number): string {
  const v = safeNum(pct);
  if (v <= 0) return '0.0%';
  if (v < 0.1) return '<0.1%';
  return `${Math.min(100, v).toFixed(1)}%`;
}

function fmtTokPerS(tps: number): string {
  const v = safeNum(tps);
  if (v <= 0) return '0';
  if (v >= 100) return Math.round(v).toLocaleString();
  return v.toFixed(1);
}

interface NormalizedStageRow {
  stage: string;
  zhLabel: string;
  shortLabel: string;
  desc: string;
  color: string;
  order: number;
  lastStepMs: number;
  lastStepPct: number;
  windowSecs: number;
  windowPct: number;
  activeVal: number;
  activePct: number;
  activeDurText: string;
}

function normalizeStages(
  stagesRaw: PrefillStageItem[] | undefined | null,
  mode: PrefillViewMode,
): {
  rows: NormalizedStageRow[];
  hasAnySample: boolean;
  hasLastSample: boolean;
  hasWindowSample: boolean;
  sumLastMs: number;
  sumWinSecs: number;
} {
  const list = Array.isArray(stagesRaw) ? stagesRaw : [];
  let sumLastMs = 0;
  let sumWinSecs = 0;
  for (const s of list) {
    sumLastMs += Math.max(0, safeNum(s.lastStepMs));
    sumWinSecs += Math.max(0, safeNum(s.windowSecs));
  }

  const hasLastSample = sumLastMs > 0;
  const hasWindowSample = sumWinSecs > 0;
  const hasAnySample = hasLastSample || hasWindowSample;

  const rows: NormalizedStageRow[] = list.map((item, idx) => {
    const meta = getStageMeta(item.stage);
    const lastMs = Math.max(0, safeNum(item.lastStepMs));
    const winSecs = Math.max(0, safeNum(item.windowSecs));
    const rawLastPct = Math.max(0, safeNum(item.lastStepPct));
    const rawWinPct = Math.max(0, safeNum(item.windowPct));

    const lastPct =
      rawLastPct > 0 ? rawLastPct : sumLastMs > 0 ? (lastMs / sumLastMs) * 100 : 0;
    const winPct =
      rawWinPct > 0 ? rawWinPct : sumWinSecs > 0 ? (winSecs / sumWinSecs) * 100 : 0;

    const activeVal = mode === 'last' ? lastMs : winSecs;
    const activePct = mode === 'last' ? lastPct : winPct;
    const activeDurText = mode === 'last' ? fmtStepMs(lastMs) : fmtWindowSecs(winSecs);

    return {
      stage: item.stage,
      zhLabel: resolveStageLabel(item),
      shortLabel: STAGE_META_MAP[item.stage]?.shortLabel || resolveStageLabel(item),
      desc: meta.desc,
      color: meta.colorVar,
      order: STAGE_META_MAP[item.stage] ? meta.order : 100 + idx,
      lastStepMs: lastMs,
      lastStepPct: lastPct,
      windowSecs: winSecs,
      windowPct: winPct,
      activeVal,
      activePct,
      activeDurText,
    };
  });

  rows.sort((a, b) => a.order - b.order);

  return {
    rows,
    hasAnySample,
    hasLastSample,
    hasWindowSample,
    sumLastMs,
    sumWinSecs,
  };
}

const FastPathBadgesSection: React.FC<{ fastPaths?: Partial<PrefillFastPathStatus> | null }> = ({
  fastPaths,
}) => {
  const fp = (fastPaths || {}) as Partial<PrefillFastPathStatus>;
  const activeCount = FAST_PATH_DEFS.reduce((acc, d) => acc + (fp[d.key] ? 1 : 0), 0);

  return (
    <div className="prefill-fastpath-card">
      <div className="prefill-fastpath-head">
        <span
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 6,
            fontSize: 'var(--text-sm)',
            fontWeight: 600,
            color: 'var(--text-primary)',
          }}
        >
          <Zap size={14} style={{ color: activeCount > 0 ? 'var(--ok)' : 'var(--text-muted)' }} />
          无损加速路径
        </span>
        <span
          className={`chip mono tnum ${activeCount > 0 ? 'chip-ok' : ''}`}
          style={{ height: 20, padding: '0 8px' }}
        >
          已激活 {activeCount} / {FAST_PATH_DEFS.length}
        </span>
      </div>

      <div className="prefill-fastpath-badges" data-testid="prefill-fastpath-badges">
        {FAST_PATH_DEFS.map((def) => {
          const active = Boolean(fp[def.key]);
          return (
            <span
              key={def.key}
              className={`prefill-fp-badge ${active ? 'is-active' : 'is-inactive'}`}
              data-fastpath={def.key}
              data-active={active ? 'true' : 'false'}
              title={`${def.label}（${active ? '已启用' : '当前未触发'}）：${def.tip}`}
            >
              {active ? (
                <CheckCircle2 size={12} style={{ flexShrink: 0 }} />
              ) : (
                <span className="prefill-fp-dot" aria-hidden="true" />
              )}
              <span>{def.label}</span>
            </span>
          );
        })}
        {INT8_TURBO_PATH_DEFS.filter((def) => Boolean(fp[def.key])).map((def) => (
          <span
            key={def.key}
            className="prefill-fp-badge is-active is-int8-turbo"
            data-fastpath={def.key}
            data-int8-badge="true"
            data-active="true"
            title={`${def.label}（已启用）：${def.tip}`}
          >
            <Zap size={12} style={{ flexShrink: 0 }} />
            <span>{def.label}</span>
          </span>
        ))}
      </div>
    </div>
  );
};

async function fallbackCopy(text: string): Promise<void> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
    }
  } catch {
    // ignore clipboard fallback error
  }
}

export const PrefillStagePanel: React.FC<PrefillStagePanelProps> = ({
  prefillStages,
  onCopy,
}) => {
  const [userMode, setUserMode] = useState<PrefillViewMode | null>(null);
  const [hoveredStage, setHoveredStage] = useState<string | null>(null);
  const [showZeroStages, setShowZeroStages] = useState(false);

  const probe = useMemo(
    () => normalizeStages(prefillStages?.stages, 'last'),
    [prefillStages?.stages],
  );

  // Default to 'last' when last-step data exists; auto-fallback to 'window' when only window cumulative exists
  const effectiveMode: PrefillViewMode =
    userMode !== null
      ? userMode
      : probe.hasLastSample || !probe.hasWindowSample
        ? 'last'
        : 'window';

  const { rows, hasAnySample, sumLastMs, sumWinSecs } = useMemo(
    () => normalizeStages(prefillStages?.stages, effectiveMode),
    [prefillStages?.stages, effectiveMode],
  );

  const lastStepTokens = Math.max(0, Math.round(safeNum(prefillStages?.lastStepTokens)));
  const lastStepMaxVis = Math.max(0, Math.round(safeNum(prefillStages?.lastStepMaxVis)));
  const lastStepTotalMs = Math.max(0, safeNum(prefillStages?.lastStepTotalMs));
  const lastStepTokPerS = Math.max(0, safeNum(prefillStages?.lastStepTokPerS));
  const windowTotalSecs = Math.max(0, safeNum(prefillStages?.windowTotalSecs));

  const isEmpty =
    !prefillStages ||
    (!hasAnySample && lastStepTotalMs <= 0 && windowTotalSecs <= 0);

  const handleCopyJson = () => {
    if (!prefillStages) return;
    const payload = JSON.stringify(prefillStages, null, 2);
    if (onCopy) {
      onCopy(payload, '预填剖析 JSON');
    } else {
      void fallbackCopy(payload);
    }
  };

  if (isEmpty) {
    const hasAnyFastPath =
      Boolean(prefillStages?.fastPaths) &&
      (FAST_PATH_DEFS.some((d) => Boolean(prefillStages?.fastPaths?.[d.key])) ||
        INT8_TURBO_PATH_DEFS.some((d) => Boolean(prefillStages?.fastPaths?.[d.key])));

    return (
      <div className="prefill-panel" data-testid="prefill-stage-panel">
        <div className="prefill-empty-card" data-testid="prefill-stage-empty">
          <Activity size={20} className="prefill-empty-icon" />
          <div>尚无预填充剖析样本 · 发起一次推理请求后将自动采集各阶段耗时拆解</div>
        </div>
        {hasAnyFastPath && <FastPathBadgesSection fastPaths={prefillStages?.fastPaths} />}
      </div>
    );
  }

  const activeRows = rows.filter((r) => r.activeVal > 0 || r.activePct > 0);
  const zeroRows = rows.filter((r) => r.activeVal <= 0 && r.activePct <= 0);
  const visibleRows = showZeroStages ? rows : activeRows;

  const peakRow =
    activeRows.length > 0
      ? activeRows.reduce((best, cur) => (cur.activePct > best.activePct ? cur : best), activeRows[0])
      : null;

  const hoveredRow = hoveredStage ? rows.find((r) => r.stage === hoveredStage) || null : null;
  const displayInspectRow = hoveredRow || peakRow;

  const modeTotalLabel =
    effectiveMode === 'last'
      ? `最近步总计 ${fmtStepMs(lastStepTotalMs > 0 ? lastStepTotalMs : sumLastMs)}`
      : `窗口累计 ${fmtWindowSecs(windowTotalSecs > 0 ? windowTotalSecs : sumWinSecs)}`;

  return (
    <div className="prefill-panel" data-testid="prefill-stage-panel">
      {/* Top Toolbar: Title + Mode Toggle + Copy JSON */}
      <div className="prefill-toolbar">
        <div className="prefill-toolbar-title-group">
          <span className="prefill-toolbar-title">预填充阶段耗时拆解</span>
          <span className="prefill-toolbar-sub mono tnum">
            窗口累计 {fmtWindowSecs(windowTotalSecs > 0 ? windowTotalSecs : sumWinSecs)}
          </span>
        </div>

        <div className="prefill-toolbar-actions">
          <div className="seg-tabs" role="tablist" aria-label="预填剖析统计维度">
            <button
              type="button"
              role="tab"
              aria-selected={effectiveMode === 'last'}
              className={`seg-tab${effectiveMode === 'last' ? ' active' : ''}`}
              data-testid="prefill-mode-last"
              onClick={() => setUserMode('last')}
            >
              最近一步
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={effectiveMode === 'window'}
              className={`seg-tab${effectiveMode === 'window' ? ' active' : ''}`}
              data-testid="prefill-mode-window"
              onClick={() => setUserMode('window')}
            >
              当前窗口累计
            </button>
          </div>

          <button
            type="button"
            className="btn btn-xs"
            data-testid="prefill-copy-json"
            onClick={handleCopyJson}
          >
            <Copy size={12} />
            复制 JSON
          </button>
        </div>
      </div>

      {/* Hero Summary Strip (4 Compact Metric Pills) */}
      <div className="prefill-hero-strip" data-testid="prefill-hero-strip">
        <div className="prefill-hero-pill">
          <span className="prefill-hero-label">最近预填 Token 数</span>
          <div className="prefill-hero-val">
            {lastStepTokens.toLocaleString()}
            <span className="prefill-hero-unit">tok</span>
          </div>
        </div>

        <div className="prefill-hero-pill">
          <span className="prefill-hero-label">最大可见上下文</span>
          <div className="prefill-hero-val">
            {lastStepMaxVis.toLocaleString()}
            <span className="prefill-hero-unit">tok</span>
          </div>
        </div>

        <div className="prefill-hero-pill">
          <span className="prefill-hero-label">最近步耗时</span>
          <div className="prefill-hero-val">
            {lastStepTotalMs >= 10
              ? lastStepTotalMs.toFixed(1)
              : lastStepTotalMs.toFixed(2)}
            <span className="prefill-hero-unit">ms</span>
          </div>
        </div>

        <div className="prefill-hero-pill is-accent">
          <span className="prefill-hero-label">实测预填速率</span>
          <div className="prefill-hero-val">
            {fmtTokPerS(lastStepTokPerS)}
            <span className="prefill-hero-unit">tok/s</span>
          </div>
        </div>
      </div>

      {/* Stacked Stage Distribution Bar + 2-Column Breakdown List */}
      <div className="prefill-dist-card">
        <div className="prefill-dist-head">
          <span className="prefill-dist-title">
            阶段耗时占比（{effectiveMode === 'last' ? '最近一步' : '当前窗口累计'}）
          </span>
          <span className="prefill-dist-meta">{modeTotalLabel}</span>
        </div>

        {activeRows.length > 0 ? (
          <>
            <div className="prefill-bar-wrap">
              <div
                className={`prefill-stage-bar${hoveredStage ? ' has-hover' : ''}`}
                data-testid="prefill-stage-bar"
                role="group"
                aria-label="预填充阶段耗时分布条"
                onMouseLeave={() => setHoveredStage(null)}
              >
                {activeRows.map((row) => {
                  const isHov = hoveredStage === row.stage;
                  const tipText = `${row.zhLabel}：${row.activeDurText}（${fmtPct(row.activePct)}）· ${row.desc}`;
                  return (
                    <button
                      key={row.stage}
                      type="button"
                      className={`prefill-stage-seg${isHov ? ' is-hovered' : ''}`}
                      data-stage={row.stage}
                      style={{
                        flexGrow: Math.max(row.activePct, 0.25),
                        flexBasis: 0,
                        background: row.color,
                      }}
                      title={tipText}
                      aria-label={tipText}
                      onMouseEnter={() => setHoveredStage(row.stage)}
                      onFocus={() => setHoveredStage(row.stage)}
                      onBlur={() => setHoveredStage(null)}
                    />
                  );
                })}
              </div>

              {displayInspectRow && (
                <div
                  className={`prefill-hover-banner${hoveredRow ? ' is-active' : ''}`}
                  data-testid="prefill-stage-tooltip"
                >
                  <div className="prefill-hover-left">
                    <span
                      className="prefill-stage-dot"
                      style={{ background: displayInspectRow.color }}
                      aria-hidden="true"
                    />
                    <strong style={{ color: 'var(--text-primary)', whiteSpace: 'nowrap' }}>
                      {displayInspectRow.zhLabel}
                    </strong>
                    <span className="prefill-hover-desc" title={displayInspectRow.desc}>
                      {hoveredRow ? displayInspectRow.desc : `主耗时阶段 · ${displayInspectRow.desc}`}
                    </span>
                  </div>
                  <span className="prefill-hover-right">
                    {displayInspectRow.activeDurText} · {fmtPct(displayInspectRow.activePct)}
                  </span>
                </div>
              )}
            </div>

            <div className="prefill-stage-grid" data-testid="prefill-stage-breakdown">
              {visibleRows.map((row) => {
                const isZero = row.activeVal <= 0 && row.activePct <= 0;
                const isPeak = !isZero && peakRow?.stage === row.stage && row.activePct >= 25;
                const isHov = hoveredStage === row.stage;
                const barWidth = isZero ? 0 : Math.min(100, Math.max(1.5, row.activePct));

                return (
                  <div
                    key={row.stage}
                    className={`prefill-stage-row${isZero ? ' is-zero' : ''}${isHov ? ' is-hovered' : ''}`}
                    data-stage-row={row.stage}
                    title={`${row.zhLabel}：${row.desc}`}
                    onMouseEnter={() => !isZero && setHoveredStage(row.stage)}
                    onMouseLeave={() => setHoveredStage(null)}
                  >
                    <div className="prefill-stage-row-top">
                      <div className="prefill-stage-name-wrap">
                        <span
                          className="prefill-stage-dot"
                          style={{ background: row.color }}
                          aria-hidden="true"
                        />
                        <span className="prefill-stage-name">{row.zhLabel}</span>
                        {isPeak && <span className="prefill-stage-peak-tag">主耗时</span>}
                      </div>

                      <div className="prefill-stage-metrics">
                        <span className="prefill-stage-dur">{row.activeDurText}</span>
                        <span className="prefill-stage-pct">{fmtPct(row.activePct)}</span>
                      </div>
                    </div>

                    <div className="prefill-row-micro-track">
                      <div
                        className="prefill-row-micro-fill"
                        style={{
                          width: `${barWidth}%`,
                          background: row.color,
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </>
        ) : (
          <div className="empty-state" style={{ padding: '16px 12px' }}>
            当前所选维度暂无非零阶段采样，可切换至「
            {effectiveMode === 'last' ? '当前窗口累计' : '最近一步'}」查看。
          </div>
        )}

        {zeroRows.length > 0 && activeRows.length > 0 && (
          <div className="prefill-zero-bar">
            <span className="prefill-zero-note">
              {showZeroStages
                ? `已展开全部 ${rows.length} 个阶段（含 ${zeroRows.length} 个当前架构未触发阶段）`
                : `已折叠 ${zeroRows.length} 个当前架构未触发阶段：${zeroRows.map((r) => r.shortLabel).join(' · ')}`}
            </span>
            <button
              type="button"
              className="prefill-zero-toggle"
              data-testid="prefill-toggle-zero-stages"
              onClick={() => setShowZeroStages((v) => !v)}
            >
              {showZeroStages ? '仅看活跃阶段' : `展开全部 (${rows.length})`}
            </button>
          </div>
        )}
      </div>

      {/* Active Lossless Fast-Path Badges */}
      <FastPathBadgesSection fastPaths={prefillStages.fastPaths} />
    </div>
  );
};

export const PrefillStageMicroBar: React.FC<PrefillStageMicroBarProps> = ({
  prefillStages,
  onOpenDetail,
}) => {
  const { rows, hasAnySample, hasLastSample, sumLastMs, sumWinSecs } = useMemo(() => {
    const p = normalizeStages(prefillStages?.stages, 'last');
    if (p.hasLastSample || !p.hasWindowSample) return p;
    return normalizeStages(prefillStages?.stages, 'window');
  }, [prefillStages?.stages]);

  const activeRows = useMemo(
    () => rows.filter((r) => r.activeVal > 0 || r.activePct > 0),
    [rows],
  );

  const topStages = useMemo(
    () => [...activeRows].sort((a, b) => b.activePct - a.activePct).slice(0, 3),
    [activeRows],
  );

  const activeFastPaths = useMemo(() => {
    const fp = prefillStages?.fastPaths;
    if (!fp) return 0;
    const base = FAST_PATH_DEFS.reduce((acc, d) => acc + (fp[d.key] ? 1 : 0), 0);
    const turbo = INT8_TURBO_PATH_DEFS.reduce((acc, d) => acc + (fp[d.key] ? 1 : 0), 0);
    return base + turbo;
  }, [prefillStages?.fastPaths]);

  const lastTokens = Math.max(0, Math.round(safeNum(prefillStages?.lastStepTokens)));
  const lastMs = Math.max(0, safeNum(prefillStages?.lastStepTotalMs)) || sumLastMs;
  const lastTps = Math.max(0, safeNum(prefillStages?.lastStepTokPerS));
  const winSecs = Math.max(0, safeNum(prefillStages?.windowTotalSecs)) || sumWinSecs;

  const isEmpty = !prefillStages || (!hasAnySample && lastMs <= 0 && winSecs <= 0);

  const handleBarClick = () => {
    if (onOpenDetail) onOpenDetail();
  };

  return (
    <div
      className={`prefill-microbar${onOpenDetail ? ' is-clickable' : ''}`}
      data-testid="prefill-stage-microbar"
      onClick={onOpenDetail ? handleBarClick : undefined}
      role={onOpenDetail ? 'button' : undefined}
      tabIndex={onOpenDetail ? 0 : undefined}
      onKeyDown={
        onOpenDetail
          ? (e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                onOpenDetail();
              }
            }
          : undefined
      }
    >
      <div className="prefill-microbar-lead">
        <span className="prefill-microbar-title">预填剖析</span>
        {!isEmpty && (
          <span className="prefill-microbar-kpi">
            {hasLastSample
              ? `${lastTokens.toLocaleString()} tok · ${fmtStepMs(lastMs)}${lastTps > 0 ? ` · ${fmtTokPerS(lastTps)} tok/s` : ''}`
              : `累计 ${fmtWindowSecs(winSecs)}`}
          </span>
        )}
      </div>

      {isEmpty ? (
        <span className="prefill-microbar-empty-text">
          尚无预填充剖析样本 · 发起一次推理请求后将自动采集各阶段耗时拆解
        </span>
      ) : (
        <>
          <div className="prefill-microbar-track" aria-hidden="true">
            {activeRows.map((row) => (
              <span
                key={row.stage}
                className="prefill-microbar-seg"
                style={{
                  flexGrow: Math.max(row.activePct, 0.3),
                  flexBasis: 0,
                  background: row.color,
                }}
                title={`${row.zhLabel}：${row.activeDurText}（${fmtPct(row.activePct)}）`}
              />
            ))}
          </div>

          <div className="prefill-microbar-legends">
            {topStages.map((row) => (
              <span key={row.stage} className="prefill-microbar-item">
                <span
                  className="prefill-stage-dot"
                  style={{ width: 7, height: 7, background: row.color }}
                  aria-hidden="true"
                />
                <span>{row.shortLabel}</span>
                <strong className="mono tnum" style={{ color: 'var(--text-primary)' }}>
                  {fmtPct(row.activePct)}
                </strong>
              </span>
            ))}
          </div>
        </>
      )}

      {activeFastPaths > 0 && (
        <span
          className="chip chip-ok mono tnum"
          style={{ height: 20, padding: '0 7px', flexShrink: 0 }}
          title={`已启用 ${activeFastPaths} 项无损预填加速路径`}
        >
          <Zap size={11} />
          {activeFastPaths} 项加速
        </span>
      )}

      {onOpenDetail && (
        <span className="prefill-microbar-action">
          剖析详情
          <ChevronRight size={12} />
        </span>
      )}
    </div>
  );
};
