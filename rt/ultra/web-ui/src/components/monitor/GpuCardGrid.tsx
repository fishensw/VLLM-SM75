import React from 'react';
import type { GpuInfo } from '../../api/types';
import { fmtRateKbps, GpuSparkline, type SparkPoint } from '../MonitorCharts';

interface GpuCardGridProps {
  gpus: GpuInfo[];
  historyMap: Map<number, SparkPoint[]>;
  pcieSampling?: string | null;
}

type GpuLevel = 'unknown' | 'low' | 'medium' | 'elevated' | 'high';

function asNum(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

function asRec(v: unknown): Record<string, unknown> | null {
  return v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
}

function gpuLevel(
  value: number | null,
  thresholds: [number, number, number] = [50, 75, 90],
): GpuLevel {
  if (value === null || !Number.isFinite(value)) return 'unknown';
  if (value < thresholds[0]) return 'low';
  if (value < thresholds[1]) return 'medium';
  if (value < thresholds[2]) return 'elevated';
  return 'high';
}

function fmtNum(v: number | null | undefined, unit = '', digits = 0): string {
  return typeof v === 'number' && Number.isFinite(v) ? `${v.toFixed(digits)}${unit}` : '—';
}

const LOAD_TOOLTIP =
  '占用：低于 50% 绿 · 50–74% 黄 · 75–89% 橙 · 90% 起红；颜色表示负载，不代表故障';
const TEMP_TOOLTIP = '温度分级：低于 60°C 绿 · 60–74°C 黄 · 75–84°C 橙 · 85°C 起红';
const PCIE_RATE_TOOLTIP = 'NVML 20ms 窗口 PCIe 实时吞吐（不唤醒 P8）';

export const GpuCardGrid: React.FC<GpuCardGridProps> = ({
  gpus,
  historyMap,
  pcieSampling = null,
}) => {
  return (
    <section className="gpu-card-section" data-testid="gpu-card-grid">
      {gpus.length === 0 ? (
        <div className="empty-state gpu-empty-state">未检测到 GPU 遥测数据。</div>
      ) : (
        <div className="gpu-card-grid" data-count={String(gpus.length)}>
          {gpus.map((g) => {
            const utilVal =
              g.util !== null && Number.isFinite(g.util)
                ? Math.min(100, Math.max(0, g.util))
                : null;
            const usedGiB =
              g.usedMiB !== null && Number.isFinite(g.usedMiB) ? g.usedMiB / 1024 : null;
            const totalGiB =
              g.totalMiB !== null && Number.isFinite(g.totalMiB) ? g.totalMiB / 1024 : null;
            const vramPct =
              usedGiB !== null && totalGiB !== null && totalGiB > 0
                ? Math.min(100, Math.max(0, (usedGiB / totalGiB) * 100))
                : null;

            const gRec = g as unknown as Record<string, unknown>;
            const pcieLink = asRec(gRec.pcieLink);
            const curGen = g.pcieGen ?? asNum(gRec.pcie_gen) ?? asNum(pcieLink?.gen);
            const maxGen = g.pcieMaxGen ?? asNum(gRec.pcie_max_gen) ?? asNum(pcieLink?.maxGen);
            const curWidth = g.pcieWidth ?? asNum(gRec.pcie_width) ?? asNum(pcieLink?.width);
            const maxWidth =
              g.pcieMaxWidth ?? asNum(gRec.pcie_max_width) ?? asNum(pcieLink?.maxWidth);
            const isDegraded =
              curGen !== null &&
              curWidth !== null &&
              maxGen !== null &&
              maxWidth !== null &&
              (curGen < maxGen || curWidth < maxWidth);

            const pcieCurrentText =
              curGen !== null || curWidth !== null
                ? `Gen${curGen ?? '—'} ×${curWidth ?? '—'}`
                : '—';
            const pcieMaxText =
              maxGen !== null || maxWidth !== null
                ? `Gen${maxGen ?? '—'} ×${maxWidth ?? '—'}`
                : '—';
            const pcieTooltip = [
              isDegraded && maxGen !== null && maxWidth !== null
                ? `当前降速，设备上限 Gen${maxGen} ×${maxWidth}`
                : maxGen !== null && maxWidth !== null
                  ? `设备上限 Gen${maxGen} ×${maxWidth}`
                  : null,
              g.bdf ? `BDF: ${g.bdf}` : null,
              pcieSampling || null,
            ]
              .filter(Boolean)
              .join(' · ');

            const vramCaption = `${fmtNum(usedGiB, '', 1)} / ${fmtNum(totalGiB, ' GiB', 1)}`;
            const vramTooltip =
              usedGiB !== null && totalGiB !== null && vramPct !== null
                ? `${usedGiB.toFixed(2)} / ${totalGiB.toFixed(2)} GiB (${vramPct.toFixed(1)}%) · ${LOAD_TOOLTIP}`
                : LOAD_TOOLTIP;

            const mappedHistory = historyMap.get(g.index);
            const fallbackSparkPts: SparkPoint[] = (g.utilSparkline || []).map((u, idx) => ({
              ts: idx,
              utilPct: u,
              vramPct: g.memSparkline?.[idx] ?? null,
              tempC: g.tempSparkline?.[idx] ?? null,
            }));
            const sparkPts: SparkPoint[] =
              mappedHistory && mappedHistory.length >= 2
                ? mappedHistory
                : fallbackSparkPts.length > 0
                  ? fallbackSparkPts
                  : mappedHistory || [];

            const isSleeping = (g.pstate || '').toUpperCase() === 'P8';
            const utilLvl = gpuLevel(utilVal);
            const vramLvl = gpuLevel(vramPct);
            const tempLvl = gpuLevel(
              g.temp !== null && Number.isFinite(g.temp) ? g.temp : null,
              [60, 75, 85],
            );

            return (
              <article
                key={g.index}
                className="gpu-card"
                data-testid={`gpu-card-${g.index}`}
                aria-label={`GPU ${g.index} ${g.name || 'GPU'}`}
              >
                {/* Row 1: Identity & Power State */}
                <div className="gpu-head">
                  <div
                    className="gpu-identity"
                    title={g.bdf || '总线地址未知'}
                    tabIndex={0}
                  >
                    <strong>GPU {g.index}</strong>
                    <span>{g.name || 'GPU'}</span>
                  </div>
                  <span className={`gpu-state${isSleeping ? ' sleeping' : ''}`}>
                    {g.pstate || '未知'}
                  </span>
                </div>

                {/* Row 2: Compute & Memory Meters */}
                <div className="gpu-meters">
                  <div className={`gpu-meter compute gpu-level-${utilLvl}`} title={LOAD_TOOLTIP}>
                    <div className="gpu-meter-label">
                      <span>GPU 利用率</span>
                      <strong>{fmtNum(utilVal, '%', 0)}</strong>
                    </div>
                    <div
                      className={`gpu-track${utilVal === null ? ' unknown' : ''}`}
                      role="progressbar"
                      aria-label="GPU 利用率"
                      aria-valuenow={utilVal !== null ? Number(utilVal.toFixed(1)) : undefined}
                      aria-valuemin={0}
                      aria-valuemax={100}
                    >
                      <div
                        className="gpu-fill"
                        style={{ width: `${utilVal ?? 0}%` }}
                      />
                    </div>
                  </div>

                  <div className={`gpu-meter memory gpu-level-${vramLvl}`} title={vramTooltip}>
                    <div className="gpu-meter-label">
                      <span>显存占用</span>
                      <strong>{vramCaption}</strong>
                    </div>
                    <div
                      className={`gpu-track${vramPct === null ? ' unknown' : ''}`}
                      role="progressbar"
                      aria-label="显存占用"
                      aria-valuenow={vramPct !== null ? Number(vramPct.toFixed(1)) : undefined}
                      aria-valuemin={0}
                      aria-valuemax={100}
                    >
                      <div
                        className="gpu-fill"
                        style={{ width: `${vramPct ?? 0}%` }}
                      />
                    </div>
                  </div>
                </div>

                {/* Row 3: 4x2 Compact Hardware Stats */}
                <dl className="gpu-stats">
                  <div>
                    <dt>功耗</dt>
                    <dd>{fmtNum(g.power, ' W', 1)}</dd>
                  </div>
                  <div title={TEMP_TOOLTIP}>
                    <dt>温度</dt>
                    <dd className={`gpu-temperature gpu-level-${tempLvl}`}>
                      {g.temp !== null && Number.isFinite(g.temp)
                        ? `${Math.round(g.temp)} °C`
                        : '—'}
                    </dd>
                  </div>
                  <div>
                    <dt>核心频率</dt>
                    <dd>{fmtNum(g.coreMHz, ' MHz', 0)}</dd>
                  </div>
                  <div>
                    <dt>显存频率</dt>
                    <dd>{fmtNum(g.memoryMHz, ' MHz', 0)}</dd>
                  </div>
                  <div title={pcieTooltip || undefined}>
                    <dt>PCIe 当前</dt>
                    <dd className={isDegraded ? 'gpu-pcie-degraded' : undefined}>
                      {pcieCurrentText}
                    </dd>
                  </div>
                  <div>
                    <dt>设备上限</dt>
                    <dd>{pcieMaxText}</dd>
                  </div>
                  <div title={PCIE_RATE_TOOLTIP}>
                    <dt>RX 进 GPU</dt>
                    <dd>{fmtRateKbps(g.rxKBps)}</dd>
                  </div>
                  <div title={PCIE_RATE_TOOLTIP}>
                    <dt>TX 出 GPU</dt>
                    <dd>{fmtRateKbps(g.txKBps)}</dd>
                  </div>
                </dl>

                {/* Row 4: Bare 36px 5-min Dual-Line Sparkline */}
                <GpuSparkline points={sparkPts} idSuffix={g.index} />
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
};
