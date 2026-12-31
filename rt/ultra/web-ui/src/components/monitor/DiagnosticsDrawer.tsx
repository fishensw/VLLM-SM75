import React, { useEffect, useRef, useState } from 'react';
import { CheckCircle2, Copy, RefreshCw, ShieldAlert, Trash2, X } from 'lucide-react';
import type {
  DiagnosticsPlan,
  DoctorReport,
  EffectiveRuntimeConfig,
  HardwareSnapshot,
  PrefillStageTelemetry,
} from '../../api/types';
import { fmtCompactNum } from '../MonitorCharts';
import { PrefillStagePanel } from './PrefillStagePanel';

export type DiagTab = 'logs' | 'doctor' | 'plan' | 'p2p' | 'config' | 'prefill';

export interface DiagnosticsDrawerProps {
  open: boolean;
  isAdmin?: boolean;
  tab: DiagTab;
  onTabChange: (tab: DiagTab) => void;
  onClose: () => void;
  busy: boolean;
  onRefresh: (tab: DiagTab) => void;
  logText: string;
  logAutoScroll: boolean;
  onToggleLogAutoScroll: (next: boolean) => void;
  onClearLogs: () => void;
  doctorRes: DoctorReport | null;
  planRes: DiagnosticsPlan | null;
  p2pSnap: HardwareSnapshot | null;
  effConfig: EffectiveRuntimeConfig | null;
  previewCmd: string;
  rtCfgInfo: Record<string, unknown>;
  runtimeFingerprint?: string | null;
  hasDebugOverrides: boolean;
  prefillStages?: PrefillStageTelemetry | null;
  onCopy: (text: string, label: string) => void;
}

function asNum(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

function asStr(v: unknown): string | null {
  return typeof v === 'string' && v.trim() ? v : null;
}

function asRec(v: unknown): Record<string, unknown> | null {
  return v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
}

function p2pBadgeStyle(token: string): React.CSSProperties {
  const t = token.trim().toUpperCase();
  if (t === 'X' || t === '-') return { color: 'var(--text-muted)', background: 'transparent' };
  if (t === 'OK' || t.startsWith('NV')) return { color: 'var(--ok)', background: 'var(--ok-soft)', borderColor: 'var(--ok-border)' };
  if (t === 'PIX' || t === 'PXB') return { color: 'var(--accent-text)', background: 'var(--accent-soft)', borderColor: 'var(--accent-border)' };
  if (t === 'PHB' || t === 'NODE') return { color: 'var(--warn)', background: 'var(--warn-soft)', borderColor: 'var(--warn-border)' };
  if (t === 'SYS') return { color: 'var(--info)', background: 'var(--info-soft)', borderColor: 'var(--info-border)' };
  return { color: 'var(--text-muted)', background: 'var(--bg-hover)' };
}

export const DiagnosticsDrawer: React.FC<DiagnosticsDrawerProps> = ({
  open,
  isAdmin = true,
  tab,
  onTabChange,
  onClose,
  busy,
  onRefresh,
  logText,
  logAutoScroll,
  onToggleLogAutoScroll,
  onClearLogs,
  doctorRes,
  planRes,
  p2pSnap,
  effConfig,
  previewCmd,
  rtCfgInfo,
  runtimeFingerprint,
  hasDebugOverrides,
  prefillStages,
  onCopy,
}) => {
  const logPreRef = useRef<HTMLPreElement | null>(null);
  const [showRawDoc, setShowRawDoc] = useState(false);
  const [showRawPlan, setShowRawPlan] = useState(false);
  const [effCliMode, setEffCliMode] = useState<'minimal' | 'full'>('minimal');

  useEffect(() => {
    if (open && tab === 'logs' && logAutoScroll && logPreRef.current) {
      logPreRef.current.scrollTop = logPreRef.current.scrollHeight;
    }
  }, [logText, open, tab, logAutoScroll]);

  if (!open) return null;

  const allTabs: Array<[DiagTab, string]> = [
    ['logs', '实时日志'],
    ['doctor', '健康诊断'],
    ['plan', '容量规划'],
    ['p2p', 'P2P 拓扑'],
    ['config', '生效参数与启动预览'],
    ['prefill', '预填剖析'],
  ];
  const visibleTabs = isAdmin ? allTabs : allTabs.filter(([k]) => k === 'prefill');

  // Normalize Doctor checks
  const doctorChecks: NonNullable<DoctorReport['checks']> = (() => {
    if (Array.isArray(doctorRes?.checks) && doctorRes.checks.length > 0) return doctorRes.checks;
    const nested = asRec(doctorRes?.data)?.checks;
    if (Array.isArray(nested)) return nested as NonNullable<DoctorReport['checks']>;
    return [];
  })();

  // Normalize P2P matrix
  const p2pMatrixObj = asRec(p2pSnap?.p2pMatrix) || asRec(p2pSnap?.p2p);
  const p2pGpus: number[] = Array.isArray(p2pMatrixObj?.gpus)
    ? (p2pMatrixObj.gpus as number[])
    : Array.isArray(p2pMatrixObj?.labels)
      ? (p2pMatrixObj.labels as string[]).map((_, i) => i)
      : [];
  const p2pRead: string[][] = Array.isArray(p2pMatrixObj?.readMatrix)
    ? (p2pMatrixObj.readMatrix as string[][])
    : Array.isArray(p2pMatrixObj?.matrix)
      ? (p2pMatrixObj.matrix as string[][])
      : [];
  const p2pWrite: string[][] = Array.isArray(p2pMatrixObj?.writeMatrix)
    ? (p2pMatrixObj.writeMatrix as string[][])
    : [];
  const switchFullMesh = Boolean(p2pMatrixObj?.switchFullMesh ?? p2pSnap?.switchFullMesh);
  const intraPairP2p = Boolean(p2pMatrixObj?.intraPairP2p);
  const allPairsP2p = Boolean(p2pMatrixObj?.allPairsP2p);
  const rawTopo = asRec(p2pMatrixObj?.rawTopo) || {};

  // Normalize Effective Runtime Config
  const effRaw = (effConfig || {}) as Record<string, unknown>;
  const effInner = asRec(effRaw.effective_config) || asRec(effRaw.effectiveConfig) || effRaw;
  const effFingerprint =
    asStr(effInner.config_fingerprint) ||
    asStr(effInner.configFingerprint) ||
    asStr(effRaw.config_fingerprint) ||
    asStr(effRaw.configFingerprint) ||
    asStr(rtCfgInfo.config_fingerprint) ||
    asStr(rtCfgInfo.configFingerprint) ||
    runtimeFingerprint ||
    '—';
  const effPreset = asStr(effInner.preset) || asStr(effRaw.preset) || asStr(rtCfgInfo.preset) || 'auto';
  const effTp = asNum(effInner.tp) ?? asNum(effRaw.tp) ?? asStr(rtCfgInfo.tp) ?? asNum(rtCfgInfo.tp) ?? '—';
  const effEp = asNum(effInner.ep) ?? asNum(effRaw.ep) ?? asStr(rtCfgInfo.ep) ?? asNum(rtCfgInfo.ep) ?? '—';
  const effDcp = asNum(effInner.dcp) ?? asNum(effRaw.dcp) ?? asStr(rtCfgInfo.dcp) ?? asNum(rtCfgInfo.dcp) ?? '—';

  const cliMinimal =
    asStr(effInner.reproducible_cli_minimal) ||
    asStr(effInner.reproducibleCliMinimal) ||
    asStr(effRaw.reproducible_cli_minimal) ||
    asStr(effRaw.reproducibleCliMinimal) ||
    '';
  const cliFull =
    asStr(effInner.reproducible_cli_full) ||
    asStr(effInner.reproducibleCliFull) ||
    asStr(effRaw.reproducible_cli_full) ||
    asStr(effRaw.reproducibleCliFull) ||
    '';
  const cliText = effCliMode === 'full' ? cliFull || cliMinimal || previewCmd : cliMinimal || cliFull || previewCmd;

  const rawDebugOverrides = Array.isArray(effInner.active_debug_overrides)
    ? effInner.active_debug_overrides
    : Array.isArray(effInner.activeDebugOverrides)
      ? effInner.activeDebugOverrides
      : Array.isArray(effRaw.active_debug_overrides)
        ? effRaw.active_debug_overrides
        : Array.isArray(effRaw.activeDebugOverrides)
          ? effRaw.activeDebugOverrides
          : [];
  const debugOverrides = rawDebugOverrides.map((d) => {
    const o = asRec(d) || {};
    return {
      name: asStr(o.env_var) || asStr(o.name) || asStr(o.key) || String(d),
      value: o.value !== undefined ? String(o.value) : '',
    };
  });

  const resolvedRows: Array<{
    key: string;
    requested: string;
    effective: string;
    source: string;
    reason: string;
  }> = (() => {
    const rpArr = Array.isArray(effInner.resolved_params)
      ? effInner.resolved_params
      : Array.isArray(effInner.resolvedParams)
        ? effInner.resolvedParams
        : Array.isArray(effRaw.resolved_params)
          ? effRaw.resolved_params
          : Array.isArray(effRaw.resolved)
            ? effRaw.resolved
            : null;
    if (rpArr) {
      return rpArr.map((item, idx) => {
        const o = asRec(item) || {};
        return {
          key: asStr(o.key) || asStr(o.name) || `param_${idx}`,
          requested: o.requested !== undefined ? JSON.stringify(o.requested) : '—',
          effective:
            o.effective !== undefined
              ? JSON.stringify(o.effective)
              : o.value !== undefined
                ? JSON.stringify(o.value)
                : '—',
          source: asStr(o.source) || 'default',
          reason: asStr(o.reason_zh) || asStr(o.reason) || '—',
        };
      });
    }
    const rpMap = asRec(effInner.resolved) || asRec(effRaw.resolved);
    if (rpMap) {
      return Object.entries(rpMap).map(([key, entry]) => {
        const o = asRec(entry);
        if (!o) {
          return { key, requested: '—', effective: String(entry), source: 'default', reason: '—' };
        }
        return {
          key,
          requested: o.requested !== undefined ? JSON.stringify(o.requested) : '—',
          effective:
            o.effective !== undefined
              ? JSON.stringify(o.effective)
              : o.value !== undefined
                ? JSON.stringify(o.value)
                : '—',
          source: asStr(o.source) || 'default',
          reason: asStr(o.reason_zh) || asStr(o.reason) || '—',
        };
      });
    }
    return [];
  })();

  return (
    <div className="slide-drawer-backdrop" onClick={onClose}>
      <div
        className="slide-drawer xl"
        data-testid="diagnostics-drawer"
        style={{ overflowX: 'hidden' }}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="slide-drawer-header">
          <div className="seg-tabs" style={{ overflowX: 'auto', minWidth: 0, maxWidth: '100%' }}>
            {visibleTabs.map(([k, label]) => (
              <button
                key={k}
                type="button"
                className={`seg-tab${tab === k ? ' active' : ''}`}
                data-testid={`diag-tab-${k}`}
                onClick={() => onTabChange(k)}
              >
                {label}
              </button>
            ))}
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexShrink: 0 }}>
            {(isAdmin || tab === 'prefill') && (
              <button type="button" className="btn btn-xs" disabled={busy} onClick={() => onRefresh(tab)}>
                <RefreshCw size={12} className={busy ? 'spin' : undefined} />
                刷新
              </button>
            )}
            <button
              type="button"
              className="btn btn-ghost btn-icon xs"
              onClick={onClose}
              aria-label="关闭诊断抽屉"
            >
              <X size={16} />
            </button>
          </div>
        </div>

        <div
          className="slide-drawer-body"
          style={{
            display: 'flex',
            flexDirection: 'column',
            padding: isAdmin && tab === 'logs' ? 0 : 18,
            overflowX: 'hidden',
          }}
        >
          {!isAdmin && tab !== 'prefill' && (
            <div className="empty-state">诊断日志与容量规划仅限管理员查看</div>
          )}

          {/* Tab 1: Live Logs */}
          {isAdmin && tab === 'logs' && (
            <div style={{ display: 'flex', flexDirection: 'column', flex: 1, minHeight: 0 }}>
              <div className="section-bar" style={{ padding: '8px 16px' }}>
                <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 'var(--text-xs)', cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={logAutoScroll}
                    onChange={(e) => onToggleLogAutoScroll(e.target.checked)}
                  />
                  <span>自动滚动（1.5s 增量拉取）</span>
                </label>
                <div style={{ display: 'flex', gap: 6 }}>
                  <button type="button" className="btn btn-xs" onClick={() => onCopy(logText, '实时日志')}>
                    <Copy size={12} />
                    复制
                  </button>
                  <button type="button" className="btn btn-xs" onClick={onClearLogs}>
                    <Trash2 size={12} />
                    清屏
                  </button>
                </div>
              </div>
              <pre ref={logPreRef} className="log-pre" style={{ flex: 1, minHeight: 0 }}>
                {logText || '(暂无日志输出)'}
              </pre>
            </div>
          )}

          {/* Tab 2: Doctor Checks */}
          {isAdmin && tab === 'doctor' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              {doctorChecks.length > 0 ? (
                <div className="data-table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>检查项</th>
                        <th>状态</th>
                        <th>说明 / 建议</th>
                      </tr>
                    </thead>
                    <tbody>
                      {doctorChecks.map((c, idx) => {
                        const st = String(c.status || '').toLowerCase();
                        const chipCls = st === 'ok' || st === 'pass' ? 'chip-ok' : st === 'warn' ? 'chip-warn' : 'chip-danger';
                        return (
                          <tr key={`${c.name}-${idx}`}>
                            <td className="mono">{c.name}</td>
                            <td>
                              <span className={`chip mono ${chipCls}`}>{c.status}</span>
                            </td>
                            <td className="secondary">{c.detail || (c.value !== undefined ? String(c.value) : '—')}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : doctorRes?.raw || doctorRes?.data ? (
                <pre className="log-pre" style={{ borderRadius: 'var(--r-md)' }}>
                  {JSON.stringify(doctorRes.data ?? doctorRes.raw, null, 2)}
                </pre>
              ) : (
                <div className="empty-state">{busy ? '正在执行健康诊断…' : '暂无健康诊断结果。'}</div>
              )}

              {doctorRes && (
                <div>
                  <button type="button" className="btn btn-xs" onClick={() => setShowRawDoc((v) => !v)}>
                    {showRawDoc ? '隐藏原始 JSON' : '查看原始 JSON'}
                  </button>
                  {showRawDoc && (
                    <pre className="log-pre" style={{ marginTop: 8, borderRadius: 'var(--r-md)' }}>
                      {JSON.stringify(doctorRes, null, 2)}
                    </pre>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Tab 3: Capacity Plan */}
          {isAdmin && tab === 'plan' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              {planRes?.capacityEstimate && (
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: 10 }}>
                  <div className="chart-card" style={{ padding: 12 }}>
                    <span className="kpi-label">每卡显存</span>
                    <span className="mono" style={{ fontSize: 'var(--text-lg)', fontWeight: 600 }}>
                      {planRes.capacityEstimate.perGpuVramMiB
                        ? `${(planRes.capacityEstimate.perGpuVramMiB / 1024).toFixed(1)} GiB`
                        : '—'}
                    </span>
                  </div>
                  <div className="chart-card" style={{ padding: 12 }}>
                    <span className="kpi-label">权重占用</span>
                    <span className="mono" style={{ fontSize: 'var(--text-lg)', fontWeight: 600 }}>
                      {planRes.capacityEstimate.weightsMiB
                        ? `${(planRes.capacityEstimate.weightsMiB / 1024).toFixed(1)} GiB`
                        : '—'}
                    </span>
                  </div>
                  <div className="chart-card" style={{ padding: 12 }}>
                    <span className="kpi-label">KV 显存预算</span>
                    <span className="mono" style={{ fontSize: 'var(--text-lg)', fontWeight: 600 }}>
                      {planRes.capacityEstimate.kvBudgetMiB
                        ? `${(planRes.capacityEstimate.kvBudgetMiB / 1024).toFixed(1)} GiB`
                        : '—'}
                    </span>
                  </div>
                  <div className="chart-card" style={{ padding: 12 }}>
                    <span className="kpi-label">最大安全上下文</span>
                    <span className="mono" style={{ fontSize: 'var(--text-lg)', fontWeight: 600 }}>
                      {fmtCompactNum(planRes.capacityEstimate.maxSafeCtxTokens)}
                    </span>
                  </div>
                </div>
              )}

              {planRes?.effectiveArgs && planRes.effectiveArgs.length > 0 && (
                <div className="chart-card">
                  <div className="chart-card-head">
                    <span className="chart-card-title">Planner 推导参数</span>
                    <button
                      type="button"
                      className="btn btn-xs"
                      onClick={() => onCopy(planRes.effectiveArgs!.join(' '), 'Plan 参数')}
                    >
                      <Copy size={12} />
                      复制
                    </button>
                  </div>
                  <pre className="log-pre" style={{ borderRadius: 'var(--r-sm)' }}>
                    {planRes.effectiveArgs.join(' ')}
                  </pre>
                </div>
              )}

              {planRes ? (
                <div>
                  {(!planRes.capacityEstimate || showRawPlan) && (
                    <pre className="log-pre" style={{ borderRadius: 'var(--r-md)' }}>
                      {JSON.stringify(planRes.data ?? planRes.raw ?? planRes, null, 2)}
                    </pre>
                  )}
                  {planRes.capacityEstimate && (
                    <button
                      type="button"
                      className="btn btn-xs"
                      style={{ marginTop: 8 }}
                      onClick={() => setShowRawPlan((v) => !v)}
                    >
                      {showRawPlan ? '隐藏完整 Plan 输出' : '查看完整 Plan 输出'}
                    </button>
                  )}
                </div>
              ) : (
                <div className="empty-state">{busy ? '正在计算容量规划…' : '暂无 Plan 输出。'}</div>
              )}
            </div>
          )}

          {/* Tab 4: P2P Topology Matrix + Legend */}
          {isAdmin && tab === 'p2p' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                <span className={`chip ${switchFullMesh ? 'chip-ok' : ''}`}>
                  {switchFullMesh ? <CheckCircle2 size={12} /> : null}
                  Switch 全互联：{switchFullMesh ? '是' : '否'}
                </span>
                <span className={`chip ${intraPairP2p ? 'chip-ok' : ''}`}>
                  同对 P2P：{intraPairP2p ? '支持' : '不支持'}
                </span>
                <span className={`chip ${allPairsP2p ? 'chip-ok' : ''}`}>
                  全卡对 P2P：{allPairsP2p ? '支持' : '部分/无'}
                </span>
              </div>

              {/* Legend */}
              <div className="p2p-legend" style={{ marginTop: 0 }}>
                <span className="secondary" style={{ fontWeight: 600 }}>图例：</span>
                <span className="p2p-legend-item">
                  <span className="chip mono" style={p2pBadgeStyle('OK')}>OK / NV*</span>
                  <span className="muted">直连 P2P / NVLink</span>
                </span>
                <span className="p2p-legend-item">
                  <span className="chip mono" style={p2pBadgeStyle('PIX')}>PIX / PXB</span>
                  <span className="muted">同 PCIe Switch 交换</span>
                </span>
                <span className="p2p-legend-item">
                  <span className="chip mono" style={p2pBadgeStyle('PHB')}>PHB / NODE</span>
                  <span className="muted">同 NUMA Host 桥</span>
                </span>
                <span className="p2p-legend-item">
                  <span className="chip mono" style={p2pBadgeStyle('SYS')}>SYS</span>
                  <span className="muted">跨 NUMA / QPI</span>
                </span>
                <span className="p2p-legend-item">
                  <span className="chip mono" style={p2pBadgeStyle('X')}>X / -</span>
                  <span className="muted">同卡或不可用</span>
                </span>
              </div>

              {p2pGpus.length > 0 && p2pRead.length > 0 ? (
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(340px, 1fr))', gap: 14 }}>
                  <div className="chart-card">
                    <span className="chart-card-title">P2P Read 矩阵</span>
                    <div className="data-table-wrap">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Src \ Dst</th>
                            {p2pGpus.map((id) => (
                              <th key={id} className="mono">
                                GPU{id}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {p2pRead.map((row, ri) => (
                            <tr key={ri}>
                              <td className="mono" style={{ fontWeight: 600 }}>
                                GPU{p2pGpus[ri] ?? ri}
                              </td>
                              {row.map((val, ci) => (
                                <td key={ci}>
                                  <span className="chip mono" style={p2pBadgeStyle(val)}>
                                    {val}
                                  </span>
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  {p2pWrite.length > 0 && (
                    <div className="chart-card">
                      <span className="chart-card-title">P2P Write 矩阵</span>
                      <div className="data-table-wrap">
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>Src \ Dst</th>
                              {p2pGpus.map((id) => (
                                <th key={id} className="mono">
                                  GPU{id}
                                </th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {p2pWrite.map((row, ri) => (
                              <tr key={ri}>
                                <td className="mono" style={{ fontWeight: 600 }}>
                                  GPU{p2pGpus[ri] ?? ri}
                                </td>
                                {row.map((val, ci) => (
                                  <td key={ci}>
                                    <span className="chip mono" style={p2pBadgeStyle(val)}>
                                      {val}
                                    </span>
                                  </td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </div>
              ) : (
                <div className="empty-state">{busy ? '正在探测 P2P 拓扑矩阵…' : '暂无 P2P 矩阵数据。'}</div>
              )}

              {Object.keys(rawTopo).length > 0 && (
                <div className="chart-card">
                  <span className="chart-card-title">链路拓扑摘要 (nvidia-smi topo)</span>
                  <pre className="log-pre" style={{ borderRadius: 'var(--r-sm)' }}>
                    {Object.entries(rawTopo)
                      .map(([k, v]) => `${k}: ${String(v)}`)
                      .join('\n')}
                  </pre>
                </div>
              )}
            </div>
          )}

          {/* Tab 5: Effective Runtime Config & CLI Preview */}
          {isAdmin && tab === 'config' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              {(hasDebugOverrides || debugOverrides.length > 0) && (
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'flex-start',
                    gap: 10,
                    padding: '11px 14px',
                    borderRadius: 'var(--r-md)',
                    background: 'var(--warn-soft)',
                    border: '1px solid var(--warn-border)',
                    color: 'var(--warn)',
                    fontSize: 'var(--text-sm)',
                  }}
                >
                  <ShieldAlert size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div>
                    <div style={{ fontWeight: 600 }}>
                      检测到调试环境变量覆写
                      {debugOverrides.length > 0 ? `（${debugOverrides.length} 项）` : ''}
                    </div>
                    {debugOverrides.length > 0 && (
                      <div className="mono" style={{ marginTop: 4, fontSize: 'var(--text-xs)' }}>
                        {debugOverrides.map((d) => `${d.name}=${d.value}`).join(', ')}
                      </div>
                    )}
                  </div>
                </div>
              )}

              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
                <span className="chip chip-accent mono">指纹：{effFingerprint}</span>
                <span className="chip mono">预设：{effPreset}</span>
                <span className="chip mono">
                  TP{effTp} · EP{effEp} · DCP{effDcp}
                </span>
              </div>

              {cliText && (
                <div className="chart-card">
                  <div className="chart-card-head">
                    <span className="chart-card-title">可复现纯 CLI 启动命令</span>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                      <div className="seg-tabs">
                        <button
                          type="button"
                          className={`seg-tab${effCliMode === 'minimal' ? ' active' : ''}`}
                          onClick={() => setEffCliMode('minimal')}
                        >
                          精简
                        </button>
                        <button
                          type="button"
                          className={`seg-tab${effCliMode === 'full' ? ' active' : ''}`}
                          onClick={() => setEffCliMode('full')}
                        >
                          全量
                        </button>
                      </div>
                      <button
                        type="button"
                        className="btn btn-xs btn-primary"
                        onClick={() => onCopy(cliText, '复现启动命令')}
                      >
                        <Copy size={12} />
                        复制命令
                      </button>
                    </div>
                  </div>
                  <pre className="log-pre" style={{ borderRadius: 'var(--r-sm)' }}>
                    {cliText}
                  </pre>
                </div>
              )}

              {resolvedRows.length > 0 ? (
                <div className="data-table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>参数</th>
                        <th>请求值</th>
                        <th>生效值</th>
                        <th>来源</th>
                        <th>决策说明</th>
                      </tr>
                    </thead>
                    <tbody>
                      {resolvedRows.map((row) => (
                        <tr key={row.key}>
                          <td className="mono">{row.key}</td>
                          <td className="mono secondary">{row.requested}</td>
                          <td className="mono" style={{ fontWeight: 600 }}>
                            {row.effective}
                          </td>
                          <td>
                            <span className="chip mono">{row.source}</span>
                          </td>
                          <td className="secondary">{row.reason}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : Object.keys(rtCfgInfo).length > 0 ? (
                <div className="chart-card">
                  <span className="chart-card-title">Prometheus 生效参数摘要 (sm75_runtime_config_info)</span>
                  <pre className="log-pre" style={{ borderRadius: 'var(--r-sm)' }}>
                    {JSON.stringify(rtCfgInfo, null, 2)}
                  </pre>
                </div>
              ) : (
                <div className="empty-state">
                  {busy ? '正在拉取生效参数…' : '当前无运行中引擎返回 /v1/runtime/config。'}
                </div>
              )}
            </div>
          )}

          {/* Tab 6: Prefill Stage Breakdown */}
          {tab === 'prefill' && (
            <PrefillStagePanel prefillStages={prefillStages} onCopy={onCopy} />
          )}
        </div>
      </div>
    </div>
  );
};
