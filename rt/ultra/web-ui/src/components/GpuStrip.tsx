import React from 'react';
import { Terminal } from 'lucide-react';
import { useApp } from '../state/AppContext';

export const GpuStrip: React.FC = () => {
  const { isAdmin, gpuTelemetry, metricsTick, setRoute, requestMonitorDrawer } = useApp();
  const gpus = gpuTelemetry?.gpus ?? [];

  const openLogs = () => {
    requestMonitorDrawer('logs');
    setRoute('monitor');
  };

  if (!gpuTelemetry?.available || gpus.length === 0) {
    return (
      <div className="gpu-strip-group">
        <button
          type="button"
          className="gpu-strip muted"
          data-testid="gpu-strip"
          onClick={() => setRoute('monitor')}
          title="GPU 遥测暂不可用，点击打开性能监控"
        >
          <span>GPU —</span>
        </button>
        {isAdmin && (
          <button
            type="button"
            className="btn btn-ghost btn-icon xs gpu-log-btn"
            data-testid="gpu-strip-logs-btn"
            onClick={openLogs}
            title="打开实时日志"
            aria-label="打开实时日志"
          >
            <Terminal size={15} />
          </button>
        )}
      </div>
    );
  }

  const maxTemp = Math.max(...gpus.map((g) => g.temp ?? 0));
  const totalPower = gpus.reduce((acc, g) => acc + (g.power ?? 0), 0);
  const usedGiB = gpus.reduce((acc, g) => acc + (g.usedMiB ?? 0), 0) / 1024;
  const totalGiB = gpus.reduce((acc, g) => acc + (g.totalMiB ?? 0), 0) / 1024;
  const allP8 = gpus.every((g) => (g.pstate || '').toUpperCase() === 'P8');
  const activePstate = gpus.find((g) => (g.pstate || '').toUpperCase() !== 'P8')?.pstate;
  const pstateLabel = allP8 ? 'P8' : activePstate || gpus[0]?.pstate || '—';

  const tempColor =
    maxTemp >= 86 ? 'var(--danger)' : maxTemp >= 78 ? 'var(--warn)' : 'var(--text-primary)';

  const tickExt = metricsTick as
    | (typeof metricsTick & {
        prefillMode?: string | null;
        decodeMode?: string | null;
        windowPrefill?: number | null;
        windowDecode?: number | null;
      })
    | null;
  const isRunning = (tickExt?.running ?? 0) > 0;
  const prefillMode = tickExt?.prefillMode ?? null;
  const decodeMode = tickExt?.decodeMode ?? null;
  const prefillVal =
    prefillMode === 'live'
      ? tickExt?.prefill
      : isRunning && prefillMode !== 'idle'
        ? (tickExt?.windowPrefill ?? tickExt?.prefill)
        : null;
  const decodeVal =
    decodeMode === 'live'
      ? tickExt?.decode
      : isRunning && decodeMode !== 'idle'
        ? (tickExt?.windowDecode ?? tickExt?.decode)
        : null;

  const hasPrefill =
    prefillVal !== null &&
    prefillVal !== undefined &&
    Number.isFinite(prefillVal) &&
    prefillVal > 0;
  const hasDecode =
    decodeVal !== null &&
    decodeVal !== undefined &&
    Number.isFinite(decodeVal) &&
    decodeVal > 0;
  const showThroughput = (isRunning || prefillMode === 'live' || decodeMode === 'live') && (hasPrefill || hasDecode);

  return (
    <div className="gpu-strip-group">
      <button
        type="button"
        className="gpu-strip tnum"
        data-testid="gpu-strip"
        onClick={() => setRoute('monitor')}
        title={`${gpus.length}× GPU · 点击前往性能监控`}
      >
        <span style={{ color: tempColor, fontWeight: 500 }}>
          {maxTemp > 0 ? `${Math.round(maxTemp)}°C` : '—°C'}
        </span>
        <span className="gpu-strip-sep" />
        <span>{totalPower > 0 ? `${Math.round(totalPower)}W` : '—W'}</span>
        <span className="gpu-strip-sep" />
        <span className="mono">
          {usedGiB.toFixed(1)}/{totalGiB.toFixed(0)}G
        </span>
        <span className="gpu-strip-sep" />
        <span
          className="mono"
          style={{ color: allP8 ? 'var(--ok)' : 'var(--text-secondary)', fontWeight: allP8 ? 600 : 500 }}
        >
          {pstateLabel}
        </span>
        {showThroughput && (
          <span className="gpu-strip-tput">
            <span className="gpu-strip-sep" />
            <span className="mono" style={{ color: 'var(--accent-text)', fontWeight: 500 }}>
              P {hasPrefill ? Math.round(prefillVal!) : 0} · D{' '}
              {hasDecode ? decodeVal!.toFixed(1) : '0'} tok/s
            </span>
          </span>
        )}
      </button>
      {isAdmin && (
        <button
          type="button"
          className="btn btn-ghost btn-icon xs gpu-log-btn"
          data-testid="gpu-strip-logs-btn"
          onClick={openLogs}
          title="打开实时日志"
          aria-label="打开实时日志"
        >
          <Terminal size={15} />
        </button>
      )}
    </div>
  );
};
